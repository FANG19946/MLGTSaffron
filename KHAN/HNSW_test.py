
#!/usr/bin/env python3

import os
import sys
import time
import csv
import numpy as np

from numpy import ndarray
from tqdm import tqdm
from typing import List, Tuple
from argparse import ArgumentParser

from data_dir import DATASETS_DIR

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CUR_DIR)

from HNSW import HNSW, BruteForce


DATASETS = [
    "imagenet",
    "imdb_wiki",
    "insta_1m",
    "mirflickr",
    "imagenet_penultimate"
]

CURRENT_DATASET = None
ALGO_NAME = None


def save_HNSW_search_times_csv(
    HNSW_times: List[float],
    naive_times: List[float],
    dataset_name: str,
    algo_name: str,
    M: int,
    efConstruction: int,
    K: int,
    ef: int
):
    os.makedirs("results", exist_ok=True)

    filename = os.path.join(
        "results",
        f"HNSW_search_times_{dataset_name.lower()}_"
        f"{algo_name.lower()}_M{M}_efC{efConstruction}_"
        f"K{K}_ef{ef}.csv"
    )

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "Query",
            "HNSW Time",
            "Naive Time"
        ])

        for i, (h, n) in enumerate(
            zip(HNSW_times, naive_times), start=1
        ):
            writer.writerow([i, h, n])

    print(f"Saved CSV to {filename}")


def test_HNSW(
    dataset: ndarray,
    query_set: ndarray,
    K: int = 10,
    M: int = 16,
    efConstruction: int = 200,
    ef: int = 50,
    verbose: int = 0
) -> Tuple[float, float, float, float, float]:

    """
    Test HNSW using cosine KNN.

    K  : Number of nearest neighbors to return.
    ef : Candidate-list size used during HNSW search.

    Returns:
        Indexing time
        Average HNSW search time
        Average brute-force search time
        Average precision@K
        Average recall@K
    """

    if K <= 0 or K > dataset.shape[0]:
        raise ValueError("K must be between 1 and dataset size")

    if ef < K or ef > dataset.shape[0]:
        raise ValueError("ef must satisfy K <= ef <= dataset size")

    if dataset.shape[1] != query_set.shape[1]:
        raise ValueError("Dataset and query dimensions do not match")

    if query_set.shape[0] == 0:
        raise ValueError("Query set cannot be empty")

    # Convert once to float32 for the C++ implementation.
    dataset = np.asarray(dataset, dtype=np.float32)
    query_set = np.asarray(query_set, dtype=np.float32)

    # --------------------------------------------------
    # Build HNSW index
    # --------------------------------------------------

    idx_start = time.time()

    HNSW_index = HNSW(
        dataset,
        num_features=dataset.shape[0],
        M=M,
        efConstruction=efConstruction,
        ef=ef,
        debug=verbose
    )

    idx_time = time.time() - idx_start
    BF_index = BruteForce(HNSW_index)

    # --------------------------------------------------
    # Search and evaluate
    # --------------------------------------------------

    total_HNSW_time = 0.0
    total_naive_time = 0.0

    total_precision = 0.0
    total_recall = 0.0

    num_queries = query_set.shape[0]

    HNSW_times = []
    naive_times = []

    for qidx in tqdm(
        range(num_queries),
        desc="Testing queries"
    ):

        query = query_set[qidx]

        # ----------------------------------------------
        # HNSW search: return K neighbors using ef
        # ----------------------------------------------

        start_time = time.perf_counter()

        retrieved_indices = HNSW_index.search(
            query,
            K,
            ef
        )

        HNSW_time = time.perf_counter() - start_time
        HNSW_times.append(HNSW_time)

        # ----------------------------------------------
        # Exact brute-force cosine KNN
        # ----------------------------------------------

        naive_start = time.perf_counter()

        true_results = BF_index.search(query, K)

        naive_time = time.perf_counter() - naive_start
        naive_times.append(naive_time)

        true_indices = [item[0] for item in true_results]

        # ----------------------------------------------
        # Precision@K and Recall@K
        # ----------------------------------------------

        retrieved_set = set(retrieved_indices)
        true_set = set(true_indices)

        true_positives = len(
            retrieved_set.intersection(true_set)
        )

        precision = true_positives / K
        recall = true_positives / K

        if verbose > 0:

            print(f"\nQuery {qidx + 1}/{num_queries}")

            print(f"  Retrieved: {len(retrieved_set)}")
            print(f"  Ground truth: {len(true_set)}")
            print(f"  True positives: {true_positives}")

            print(f"  Precision@K: {precision:.4f}")
            print(f"  Recall@K: {recall:.4f}")

        total_HNSW_time += HNSW_time
        total_naive_time += naive_time

        total_precision += precision
        total_recall += recall

    # --------------------------------------------------
    # Average metrics
    # --------------------------------------------------

    avg_HNSW_time = 1000.0 * total_HNSW_time / num_queries
    avg_naive_time = 1000.0 * total_naive_time / num_queries

    avg_precision = total_precision / num_queries
    avg_recall = total_recall / num_queries

    # --------------------------------------------------
    # Save timings
    # --------------------------------------------------

    save_HNSW_search_times_csv(
        HNSW_times,
        naive_times,
        CURRENT_DATASET,
        ALGO_NAME,
        M,
        efConstruction,
        K,
        ef
    )

    return (
        idx_time,
        avg_HNSW_time,
        avg_naive_time,
        avg_precision,
        avg_recall
    )


# ======================================================
# Main
# ======================================================

if __name__ == "__main__":

    parser = ArgumentParser(
        "Test HNSW cosine KNN implementation"
    )

    parser.add_argument(
        "--data-path", "-p",
        type=str,
        default=DATASETS_DIR
    )

    parser.add_argument(
        "--dataset", "-d",
        type=str,
        nargs="+",
        default=["imagenet"]
    )

    parser.add_argument(
        "--num-features", "-n",
        type=int,
        default=-1
    )

    parser.add_argument(
        "--num-queries", "-q",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--K",
        type=int,
        default=10
    )

    parser.add_argument(
        "--M",
        type=int,
        default=16
    )

    parser.add_argument(
        "--efConstruction",
        type=int,
        default=200
    )

    parser.add_argument(
        "--ef",
        type=int,
        default=50
    )

    parser.add_argument(
        "--verbose", "-v",
        type=int,
        default=0
    )

    args = parser.parse_args()

    datasets_to_run = args.dataset

    if "all" in datasets_to_run:
        datasets_to_run = DATASETS

    for dname in datasets_to_run:

        CURRENT_DATASET = dname

        data_path = os.path.join(
            args.data_path,
            dname
        )

        try:

            full_dataset = np.load(
                os.path.join(data_path, "X.npy")
            )

            full_query_set = np.load(
                os.path.join(data_path, "Q.npy")
            )

        except FileNotFoundError:

            print(
                f"\n[Error] Dataset files not found "
                f"in {data_path}. Skipping."
            )

            continue

        if args.num_features > 0:
            full_dataset = full_dataset[:args.num_features, :]

        if args.num_queries > 0:
            full_query_set = full_query_set[:args.num_queries, :]

        ALGO_NAME = "HNSW"

        print(
            f"\n>>> Running: Dataset={dname}, "
            f"K={args.K}, "
            f"M={args.M}, "
            f"efConstruction={args.efConstruction}, "
            f"ef={args.ef}"
        )

        (
            idx_time,
            avg_HNSW_time,
            avg_naive_time,
            avg_precision,
            avg_recall
        ) = test_HNSW(
            full_dataset,
            full_query_set,
            args.K,
            args.M,
            args.efConstruction,
            args.ef,
            args.verbose
        )

        os.makedirs("results", exist_ok=True)

        with open("results/HNSW_results.txt", "a") as f:

            def log(msg):
                print(msg)
                print(msg, file=f)

            log(f"--- Results for HNSW on {dname.upper()} ---")
            log(f"Indexing Time: {idx_time:.6f} seconds")
            log(f"Number of Items in Dataset: {full_dataset.shape[0]}")
            log(f"Number of Features: {full_dataset.shape[1]}")
            log(f"Number of Queries Tested: {full_query_set.shape[0]}")
            log(f"K: {args.K}")
            log(f"M: {args.M}")
            log(f"efConstruction: {args.efConstruction}")
            log(f"ef: {args.ef}")
            log(f"Avg HNSW Search: {avg_HNSW_time:.1f} ms")
            log(f"Avg Naive Search: {avg_naive_time:.1f} ms")
            log(f"Avg Precision@K: {avg_precision:.4f}")
            log(f"Avg Recall@K: {avg_recall:.4f}")
            log("")
