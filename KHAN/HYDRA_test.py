
#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")
import os
import sys
import time
import csv
import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray
from tqdm import tqdm
from typing import List, Tuple, Set
from argparse import ArgumentParser
from data_dir import DATASETS_DIR
import json
import math
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CUR_DIR)

DATASETS = [
    "imagenet",
    "imdb_wiki",
    "insta_1m",
    "mirflickr",
    "imagenet_penultimate"
]

from HYDRA import HYDRA

CURRENT_DATASET = None
ALGO_NAME = None


GROUND_TRUTH_DIR = "/mnt/Drive4/GroundTruth"


class AngularGroundTruth:

    def __init__(self, dataset_name):

        self.path = os.path.join(
            GROUND_TRUTH_DIR,
            dataset_name,
            "angles_30"
        )

        if not os.path.isdir(self.path):
            raise FileNotFoundError(
                f"Ground truth not found: {self.path}"
            )

        # Load metadata.
        with open(
            os.path.join(self.path, "manifest.json"),
            "r"
        ) as f:
            self.manifest = json.load(f)

        # Memory-map the ground truth files (read-only).
        self.offsets = np.load(
            os.path.join(self.path, "offsets.npy"),
            mmap_mode="r"
        )

        self.ids = np.memmap(
            os.path.join(self.path, "ids.bin"),
            dtype=np.uint32,
            mode="r"
        )

        self.similarities = np.memmap(
            os.path.join(self.path, "similarities.bin"),
            dtype=np.float32,
            mode="r"
        )

        print(
            f"Loaded ground truth for {dataset_name}: "
            f"{len(self.ids):,} matching points"
        )

    def get(self, query_id, angle, num_features=None):

        start = int(self.offsets[query_id])
        end = int(self.offsets[query_id + 1])

        query_sims = self.similarities[start:end]

        threshold = np.float32(
            math.cos(math.radians(angle))
        )

        # Similarities are sorted in descending order.
        count = np.searchsorted(
            -query_sims,
            -threshold,
            side="right"
        )

        # Return the matching point IDs.
        result = self.ids[start:start + count]

        # Support experiments using a subset of the dataset.
        if num_features is not None:
            result = result[result < num_features]

        return result


def plot_saffron_search_times(
    saffron_times: List[float],
    dataset_name: str,
    algo_name: str,
):
    os.makedirs("plots", exist_ok=True)

    queries = range(1, len(saffron_times) + 1)
    times_ms = [t * 1000 for t in saffron_times]

    plt.figure(figsize=(12, 5))
    plt.bar(queries, times_ms)
    plt.xlabel("Query Number")
    plt.ylabel("Search Time (ms)")
    plt.title(f"Search Times - {dataset_name} - {algo_name}")
    plt.grid(axis="y", alpha=0.3)

    filename = os.path.join(
        "plots",
        f"search_times_{dataset_name.lower()}_{algo_name.lower()}.png"
    )

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Saved plot to {filename}")


def save_HYDRA_search_times_csv(
    HYDRA_times: List[float],
    naive_times: List[float],
    hash_times: List[float],
    probe_times: List[float],
    verification_times: List[float],
    false_candidate_rates: List[float],
    postings_traversed: List[float],
    verified_counts: List[float],
    rejected_counts: List[float],
    dataset_name: str,
    algo_name: str,
    num_degrees,
):
    os.makedirs("results", exist_ok=True)

    filename = os.path.join(
        "results",
        f"HYDRA_search_times_{dataset_name.lower()}_{algo_name.lower()}_{num_degrees}deg.csv"
    )

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "Query",
            "HYDRA Time",
            "Naive Time",
            "Hash Time",
            "Probe Time",
            "Verification Time",
            "Candidate Rejection Rate",
            "Postings Traversed",
            "Verified Counts",
            "Rejected Counts"
        ])

        for i, values in enumerate(zip(
            HYDRA_times,
            naive_times,
            hash_times,
            probe_times,
            verification_times,
            false_candidate_rates,
            postings_traversed,
            verified_counts,
            rejected_counts
        ), start=1):
            writer.writerow([i, *values])

    print(f"Saved CSV to {filename}")


def test_HYDRA(
    dataset: ndarray,
    query_set: ndarray,
    num_neighbors: int,
    ground_truth,
    algo_name: str = "HYDRA",
    num_hashes: int = 512,
    num_degrees: float = 10,
    hash_bits: int = 1,
    verbose: int = 0,
    g: float = 0.2,
    epsilon: int = 0,
    ef: int = 10,
    M: int = 8,
    M0: int = 8,
    mL: float = 0.0,
) -> Tuple[float, float, float, float, float, float, float, float, float,
           float, float, int]:

    idx_start = time.time()

    if algo_name == "HYDRA":
        HYDRA_index = HYDRA(
            dataset,
            num_neighbors,
            dataset.shape[0],
            num_hashes=num_hashes,
            hash_bits=hash_bits,
            num_degrees=num_degrees,
            cover_fraction=0.99,
            debug=verbose,
            g=g,
            epsilon=epsilon,
            ef=ef,
            M=M,
            M0=M0,
            mL=mL
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    idx_time = time.time() - idx_start

    total_HYDRA_time = 0.0
    total_naive_time = 0.0
    total_precision = 0.0
    total_recall = 0.0
    total_dot_prods = 0

    num_queries = query_set.shape[0]

    HYDRA_times = []
    naive_times = []

    # These metrics were specific to KHAN's hash-table probing.
    # HYDRA does not currently expose them.
    # hash_times = []
    # probe_times = []
    # verification_times = []
    # false_candidate_rates = []
    # postings_traversed_list = []
    # verified_counts_list = []
    # rejected_counts_list = []
    hash_times = []
    setup_times = []
    coordinated_times = []
    filter_times = []
    reset_times = []
    probe_times = []

    for qidx in tqdm(range(num_queries), desc="Testing queries"):
        query = query_set[qidx]

        # HYDRA search
        # start_time = time.time()
        # retrieved_indices = HYDRA_index.search(query)
        # HYDRA_time = time.time() - start_time
        # HYDRA search
        retrieved_indices, stats = HYDRA_index.search(query)

        hashing_time = stats["hashing_time"]
        setup_time = stats["setup_time"]
        coordinated_time = stats["coordinated_time"]
        filter_time = stats["filter_time"]
        reset_time = stats["reset_time"]
        probing_time = stats["probing_time"]
        total_dot_prods += stats["dot_prods_taken"]

        HYDRA_time = (
            hashing_time
            + setup_time
            + coordinated_time
            + filter_time
            + reset_time
        )

        HYDRA_times.append(HYDRA_time)

        hash_times.append(hashing_time)
        setup_times.append(setup_time)
        coordinated_times.append(coordinated_time)
        filter_times.append(filter_time)
        reset_times.append(reset_time)
        probe_times.append(probing_time)

        # HYDRA brute-force ground truth
        # true_indices, naive_time = HYDRA_index.bruteSearch(query)
        # naive_times.append(naive_time)
        # Precomputed ground truth
        true_indices = ground_truth.get(
            qidx,
            num_degrees,
            dataset.shape[0]
        )



        # Precision and recall
        retrieved_set: Set[int] = set(retrieved_indices)
        true_set: Set[int] = set(true_indices)

        true_positives = len(retrieved_set.intersection(true_set))

        precision = (
            true_positives / len(retrieved_set)
            if retrieved_set else 1.0
        )

        recall = (
            true_positives / len(true_set)
            if true_set else 0.0
        )

        if not retrieved_set and not true_set:
            precision = 1.0
            recall = 1.0

        false_positives = sorted(retrieved_set - true_set)
        false_negatives = sorted(true_set - retrieved_set)

        if verbose > 0:
            print(f"Query {qidx + 1}/{num_queries}:")
            print(f"  False positives ({len(false_positives)}): {false_positives}")
            print(f"  False negatives ({len(false_negatives)}): {false_negatives}")
            print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}")

        total_HYDRA_time += HYDRA_time
        # total_naive_time += naive_time
        total_precision += precision
        total_recall += recall

    avg_HYDRA_time = np.mean(HYDRA_times)
    # avg_naive_time = np.mean(naive_times) * 1000
    avg_naive_time = float("nan")

    avg_hash_time = np.mean(hash_times)
    avg_setup_time = np.mean(setup_times)
    avg_coordinated_time = np.mean(coordinated_times)
    avg_filter_time = np.mean(filter_times)
    avg_reset_time = np.mean(reset_times)
    avg_probe_time = np.mean(probe_times)
    avg_dot_prods = total_dot_prods / num_queries

    avg_precision = (total_precision / num_queries) * 100
    avg_recall = (total_recall / num_queries) * 100

    num_masks_ = HYDRA_index.num_masks_

    # save_HYDRA_search_times_csv(
    #     HYDRA_times,
    #     naive_times,
    #     hash_times,
    #     probe_times,
    #     verification_times,
    #     false_candidate_rates,
    #     postings_traversed_list,
    #     verified_counts_list,
    #     rejected_counts_list,
    #     CURRENT_DATASET,
    #     ALGO_NAME,
    #     num_degrees
    # )

    return (
        idx_time,
        avg_HYDRA_time,
        avg_naive_time,
        avg_precision,
        avg_recall,
        avg_hash_time,
        avg_setup_time,
        avg_coordinated_time,
        avg_filter_time,
        avg_reset_time,
        avg_probe_time,
        avg_dot_prods,
        num_masks_
    )

if __name__ == "__main__":

    parser = ArgumentParser("Test HYDRA implementation")

    parser.add_argument(
        "--data-path", "-p",
        type=str,
        default=DATASETS_DIR,
        help="Path to the datasets' directory"
    )

    parser.add_argument(
        "--dataset", "-d",
        type=str,
        nargs="+",
        default=["imagenet"],
        help="Dataset name(s)"
    )

    parser.add_argument(
        "--num-features", "-n",
        type=int,
        default=-1,
        help="Number of dataset items to use (default: all)"
    )

    parser.add_argument(
        "--num-queries", "-q",
        type=int,
        default=10000,
        help="Number of queries to test"
    )

    parser.add_argument(
        "--num-neighbors", "--k-val", "-k",
        type=int,
        default=10,
        help="Number of nearest neighbors"
    )

    parser.add_argument(
        "--algo", "-a",
        type=str,
        nargs="+",
        choices=["HYDRA"],
        default=["HYDRA"],
        help="Algorithm to test"
    )

    parser.add_argument(
        "--num-hashes",
        type=int,
        nargs="+",
        default=[512],
        help="Number of hashes"
    )

    parser.add_argument(
        "--hash-bits",
        type=int,
        nargs="+",
        default=[1],
        help="Bits per hash"
    )

    parser.add_argument(
        "--num-degrees",
        type=str,
        default="10",
        choices=["5", "10", "15", "20", "25", "30", "all"],
        help="Cone angle in degrees"
    )

    parser.add_argument(
        "--verbose", "-v",
        type=int,
        default=0,
        help="Verbosity level"
    )
    parser.add_argument(
        "--g",
        type=float,
        default=0.2,
        help="Coordinated search parameter g"
    )

    parser.add_argument(
        "--epsilon",
        type=int,
        default=0,
        help="Mask size epsilon"
    )
    parser.add_argument(
        "--ef",
        type=int,
        default=10,
        help="efSearch parameter"
    )
    parser.add_argument(
        "--M",
        type=int, 
        default=8
    )
    parser.add_argument(
        "--M0",
        type=int, 
        default=8
    )
    parser.add_argument(
        "--mL",
        type=float, 
        default=0.0
    )
    args = parser.parse_args()

    datasets_to_run = args.dataset

    if "all" in datasets_to_run:
        datasets_to_run = DATASETS

    if args.num_degrees == "all":
        degrees_to_run = [5, 10, 15, 20, 25, 30]
    else:
        degrees_to_run = [int(args.num_degrees)]

    for dname in datasets_to_run:
        CURRENT_DATASET = dname

        data_path = os.path.join(args.data_path, dname)

        try:
            full_dataset = np.load(os.path.join(data_path, "X.npy"))
            full_query_set = np.load(os.path.join(data_path, "Q.npy"))
            ground_truth = AngularGroundTruth(dname)
        except FileNotFoundError:
            print(f"\n[Error] Dataset files not found in {data_path}. Skipping.")
            continue

        if args.num_features > 0:
            full_dataset = full_dataset[:args.num_features, :]

        if args.num_queries > 0:
            full_query_set = full_query_set[:args.num_queries, :]

        for algo in args.algo:
            ALGO_NAME = algo

            for num_degrees in degrees_to_run:
                for nh, hb in zip(args.num_hashes, args.hash_bits):

                    print(
                        f"\n>>> Running: Dataset={dname}, Algo={algo}, "
                        f"k={args.num_neighbors}, hashes={nh}, "
                        f"bits={hb}, num_degrees={num_degrees}"
                    )

                    results = test_HYDRA(
                        full_dataset,
                        full_query_set,
                        args.num_neighbors,
                        ground_truth,
                        algo,
                        nh,
                        num_degrees,
                        hb,
                        args.verbose,
                        g=args.g,
                        epsilon=args.epsilon,
                        ef=args.ef,
                        M=args.M,
                        M0=args.M0,
                        mL=args.mL
                    )

                    (
                        idx_time,
                        avg_HYDRA_time,
                        avg_naive_time,
                        avg_precision,
                        avg_recall,
                        avg_hash_time,
                        avg_setup_time,
                        avg_coordinated_time,
                        avg_filter_time,
                        avg_reset_time,
                        avg_probe_time,
                        avg_dot_prods,
                        num_masks_
                    ) = results

                    with open("HYDRA_results.txt", "a") as f:

                        def log(msg):
                            print(msg)
                            print(msg, file=f)

                        log(f"--- Results for {algo.upper()} on {dname.upper()} ---")
                        log(f"Indexing Time: {idx_time:.6f} seconds")
                        log(f"Number of Masks Used: {num_masks_}")
                        log(
                            f"Number of Items in Dataset: "
                            f"{full_dataset.shape[0]}"
                        )
                        log(f"Number of Queries Tested: {full_query_set.shape[0]}")
                        log(f"Number of Degrees: {num_degrees:.1f}")
                        # log(f"Avg Naive Search: {avg_naive_time:.2f} ms")
                        log(f"Avg Precision: {avg_precision:.0f}")
                        log(f"Avg Recall: {avg_recall:.0f}")
                        log(f"Avg Hashing: {avg_hash_time:.1f} ms")
                        log(f"Avg Search Setup: {avg_setup_time:.1f} ms")
                        log(f"Avg Coordinated Search: {avg_coordinated_time:.1f} ms")
                        log(f"Avg Final Filter: {avg_filter_time:.1f} ms")
                        log(f"Avg Reset: {avg_reset_time:.1f} ms")
                        log(f"Avg Total Probing: {avg_probe_time:.1f} ms")
                        log(f"Avg Dot Products per Query: {avg_dot_prods:,.0f}")
                        log(f"Avg HYDRA Search: {avg_HYDRA_time:.2f} ms")
                        log("")
