
#!/usr/bin/env python3
"""
Generate reusable cosine/angular range-search ground truth on a CUDA GPU.

Computes ground truth only for the maximum angle (30 degrees).

All smaller angular ground truths can subsequently be recovered using
the stored cosine similarities, without recomputing anything.

Output format:

GroundTruth/
    imagenet/
        angles_30/
            ids.bin
            similarities.bin
            offsets.npy
            manifest.json

For query q:
    start = offsets[q]
    end   = offsets[q + 1]

    ids = ids[start:end]
    similarities = similarities[start:end]

Results for every query are sorted by descending similarity.

To recover ground truth for angle theta:
    cosine_similarity >= cos(theta)

Since similarities are sorted, binary search can find the
endpoint of each angular range efficiently.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch


MAX_ANGLE = 30

ANGLES = (5, 10, 15, 20, 25, 30)

DEFAULT_DATASET_DIR = Path("/mnt/Drive1/Datasets_NNSearch")
DEFAULT_OUTPUT_DIR = Path("/mnt/Drive4/GroundTruth")


def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize rows. Zero vectors remain zero."""
    norms = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x / torch.clamp(norms, min=1e-12)


def main():

    parser = argparse.ArgumentParser(
        description="Generate reusable angular ground truth up to 30 degrees."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset directory name, e.g. imagenet or imdb_wiki"
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATASET_DIR
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_DIR
    )

    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--dataset-chunk-size",
        type=int,
        default=100000
    )

    parser.add_argument(
        "--device",
        default="cuda"
    )

    args = parser.parse_args()

    if args.query_batch_size < 1 or args.dataset_chunk_size < 1:
        raise ValueError("Batch sizes must be positive.")

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is not available in this Python environment.")

    # ---------------------------------------------------------
    # Dataset paths
    # ---------------------------------------------------------

    dataset_dir = args.data_root / args.dataset

    x_path = dataset_dir / "X.npy"
    q_path = dataset_dir / "Q.npy"

    if not x_path.is_file() or not q_path.is_file():
        raise FileNotFoundError(
            f"Expected both:\n{x_path}\n{q_path}"
        )

    # ---------------------------------------------------------
    # Output directory
    # ---------------------------------------------------------

    output_dir = args.output_root / args.dataset
    run_dir = output_dir / "angles_30"

    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"{run_dir} already contains files.\n"
            "Choose another --output-root or move the existing results."
        )

    run_dir.mkdir(parents=True, exist_ok=True)

    ids_path = run_dir / "ids.bin"
    similarities_path = run_dir / "similarities.bin"
    offsets_path = run_dir / "offsets.npy"

    # ---------------------------------------------------------
    # Load datasets using memory mapping
    # ---------------------------------------------------------

    print(f"Loading {x_path} and {q_path}...")

    X = np.load(x_path, mmap_mode="r")
    Q = np.load(q_path, mmap_mode="r")

    if X.ndim != 2 or Q.ndim != 2 or X.shape[1] != Q.shape[1]:
        raise ValueError(
            f"Incompatible shapes: X={X.shape}, Q={Q.shape}"
        )

    if len(X) == 0 or len(Q) == 0:
        raise ValueError("Dataset and query arrays must be non-empty.")

    if len(X) > np.iinfo(np.uint32).max:
        raise ValueError("Dataset is too large for uint32 point IDs.")

    device = torch.device(args.device)

    print(f"X shape: {X.shape}")
    print(f"Q shape: {Q.shape}")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    print(f"Maximum angle: {MAX_ANGLE} degrees")
    print(f"Similarity threshold: {math.cos(math.radians(MAX_ANGLE)):.8f}")

    # ---------------------------------------------------------
    # Normalize queries
    # ---------------------------------------------------------

    print("\nNormalizing queries...")

    queries = torch.as_tensor(
        np.asarray(Q, dtype=np.float32).copy(),
        device=device
    )

    queries = normalize_rows(queries)

    # ---------------------------------------------------------
    # Ground truth storage
    # ---------------------------------------------------------

    offsets = [0]

    total_ids = 0

    threshold = math.cos(math.radians(MAX_ANGLE))

    start_time = time.perf_counter()

    print("\nStarting ground-truth computation...\n")

    # ---------------------------------------------------------
    # Process queries in batches
    # ---------------------------------------------------------

    with open(ids_path, "wb") as ids_file, \
         open(similarities_path, "wb") as similarities_file:

        for q_start in range(0, len(Q), args.query_batch_size):

            q_end = min(
                q_start + args.query_batch_size,
                len(Q)
            )

            q_batch = queries[q_start:q_end]

            batch_size = q_end - q_start

            # Accumulate matching IDs and similarities for each query.
            query_ids = [[] for _ in range(batch_size)]
            query_similarities = [[] for _ in range(batch_size)]

            # -------------------------------------------------
            # Scan dataset in chunks
            # -------------------------------------------------

            for x_start in range(0, len(X), args.dataset_chunk_size):

                x_end = min(
                    x_start + args.dataset_chunk_size,
                    len(X)
                )

                x_chunk_np = np.asarray(
                    X[x_start:x_end],
                    dtype=np.float32
                )

                x_chunk = torch.as_tensor(
                    x_chunk_np.copy(),
                    device=device
                )

                x_chunk = normalize_rows(x_chunk)

                # [query_batch_size, dataset_chunk_size]
                similarities = q_batch @ x_chunk.T

                # Find all points satisfying the 30-degree condition.
                hit_rows, hit_cols = torch.where(
                    similarities >= threshold
                )

                if hit_rows.numel():

                    hit_rows_cpu = hit_rows.cpu().numpy()

                    hit_cols_cpu = hit_cols.cpu().numpy()

                    hit_similarities_cpu = similarities[
                        hit_rows, hit_cols
                    ].cpu().numpy()

                    # Convert chunk-local IDs to global dataset IDs.
                    hit_ids_cpu = (
                        hit_cols_cpu.astype(np.uint64) + x_start
                    ).astype(np.uint32)

                    # Accumulate results for each query.
                    for local_q in np.unique(hit_rows_cpu):

                        mask = hit_rows_cpu == local_q

                        query_ids[int(local_q)].append(
                            hit_ids_cpu[mask]
                        )

                        query_similarities[int(local_q)].append(
                            hit_similarities_cpu[mask]
                        )

                del x_chunk, similarities

            # -------------------------------------------------
            # Sort and write each query's results
            # -------------------------------------------------

            for local_q in range(batch_size):

                if query_ids[local_q]:

                    ids = np.concatenate(
                        query_ids[local_q]
                    )

                    sims = np.concatenate(
                        query_similarities[local_q]
                    )

                    # Sort by descending cosine similarity.
                    order = np.argsort(-sims, kind="stable")

                    ids = ids[order]
                    sims = sims[order]

                    # Write aligned arrays.
                    ids.tofile(ids_file)
                    sims.astype(
                        np.float32,
                        copy=False
                    ).tofile(similarities_file)

                    total_ids += len(ids)

                # Record the endpoint of this query.
                offsets.append(total_ids)

            elapsed = time.perf_counter() - start_time

            print(
                f"Processed queries {q_start}:{q_end} / {len(Q)} "
                f"| Matches: {total_ids:,} "
                f"| Elapsed: {elapsed:.1f}s",
                flush=True
            )

    # ---------------------------------------------------------
    # Save offsets
    # ---------------------------------------------------------

    np.save(
        offsets_path,
        np.asarray(offsets, dtype=np.uint64)
    )

    # ---------------------------------------------------------
    # Save manifest
    # ---------------------------------------------------------

    elapsed = time.perf_counter() - start_time

    manifest = {
        "dataset": args.dataset,

        "dataset_file": str(x_path),
        "query_file": str(q_path),

        "dataset_shape": list(X.shape),
        "query_shape": list(Q.shape),

        "dtype": "float32",

        "similarity": "cosine",

        "normalization": (
            "L2 row normalization; zero vectors unchanged"
        ),

        "maximum_angle_degrees": MAX_ANGLE,

        "available_angles_degrees": list(ANGLES),

        "condition": (
            "cosine_similarity >= cos(angle_degrees)"
        ),

        "ids_file": "ids.bin",
        "id_dtype": "uint32",

        "similarities_file": "similarities.bin",
        "similarity_dtype": "float32",

        "offsets_file": "offsets.npy",
        "offset_dtype": "uint64",

        "sort_order": "descending cosine similarity",

        "total_matching_ids": total_ids,

        "query_batch_size": args.query_batch_size,
        "dataset_chunk_size": args.dataset_chunk_size,

        "device": str(device),

        "elapsed_seconds": elapsed,

        "format": (
            "For query q, read IDs and similarities from "
            "[offsets[q]:offsets[q+1]]."
        )
    }

    with open(
        run_dir / "manifest.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(manifest, f, indent=2)

    # ---------------------------------------------------------
    # Final report
    # ---------------------------------------------------------

    ids_size = ids_path.stat().st_size
    similarities_size = similarities_path.stat().st_size
    offsets_size = offsets_path.stat().st_size

    print("\n" + "=" * 60)
    print("GROUND TRUTH GENERATION COMPLETE")
    print("=" * 60)

    print(f"Dataset: {args.dataset}")
    print(f"Queries: {len(Q):,}")
    print(f"Dataset points: {len(X):,}")
    print(f"Maximum angle: {MAX_ANGLE} degrees")

    print(f"\nTotal matching IDs: {total_ids:,}")

    print(f"\nStorage:")
    print(f"IDs:           {ids_size / (1024**3):.3f} GB")
    print(f"Similarities:  {similarities_size / (1024**3):.3f} GB")
    print(f"Offsets:       {offsets_size / (1024**2):.3f} MB")

    total_size = ids_size + similarities_size + offsets_size

    print(f"Total:         {total_size / (1024**3):.3f} GB")

    print(f"\nElapsed: {elapsed:.2f} seconds")

    print(f"\nSaved to: {run_dir}")

    print("\nAvailable angles:", ANGLES)


if __name__ == "__main__":
    main()
