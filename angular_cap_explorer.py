
import os
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# CONFIGURATION: UPDATE THESE PATHS TO YOUR ACTUAL FILES
# ============================================================

DATASETS = {
    "ImageNet": {
        "X": "/mnt/Drive1/Datasets_NNSearch/imagenet/X.npy",
        "Q": "/mnt/Drive1/Datasets_NNSearch/imagenet/Q.npy",
    },
    "IMDB-WIKI": {
        "X": "/mnt/Drive1/Datasets_NNSearch/imdb_wiki/X.npy",
        "Q": "/mnt/Drive1/Datasets_NNSearch/imdb_wiki/Q.npy",
    },
    "Instagram 1M": {
        "X": "/mnt/Drive1/Datasets_NNSearch/insta_1m/X.npy",
        "Q": "/mnt/Drive1/Datasets_NNSearch/insta_1m/Q.npy",
    },
    "MirFlickr": {
        "X": "/mnt/Drive1/Datasets_NNSearch/mirflickr/X.npy",
        "Q": "/mnt/Drive1/Datasets_NNSearch/mirflickr/Q.npy",
    },
    # "Avazu": {
    #     "X": "/mnt/Drive1/Datasets_NNSearch/avazu/X.npy",
    #     "Q": "/mnt/Drive1/Datasets_NNSearch/avazu/Q.npy",
    # },
    # "KDD": {
    #     "X": "/mnt/Drive1/Datasets_NNSearch/kddb/X.npy",
    #     "Q": "/mnt/Drive1/Datasets_NNSearch/kddb/Q.npy",
    # },
    "ImageNet Penultimate": {
    "X": "/mnt/Drive1/Datasets_NNSearch/imagenet_penultimate/X.npy",
    "Q": "/mnt/Drive1/Datasets_NNSearch/imagenet_penultimate/Q.npy",
},
}

ANGLES = [5, 10, 15, 20, 25, 30]

CACHE_DIR = Path("./angular_cap_cache")
CACHE_DIR.mkdir(exist_ok=True)

# ============================================================
# DATA LOADING
# ============================================================

@st.cache_resource
def load_dataset(name):
    paths = DATASETS[name]

    X = np.load(paths["X"], mmap_mode="r")
    Q = np.load(paths["Q"], mmap_mode="r")

    if X.ndim != 2 or Q.ndim != 2:
        raise ValueError("X and Q must be 2D matrices.")

    if X.shape[1] != Q.shape[1]:
        raise ValueError("Query and database dimensions do not match.")

    return X, Q


# ============================================================
# CACHE KEY
# ============================================================

def get_cache_path(name, X_path, Q_path, sample_size, seed):
    h = hashlib.md5()

    for path in [X_path, Q_path]:
        p = Path(path)
        h.update(str(p.resolve()).encode())
        h.update(str(p.stat().st_mtime_ns).encode())
        h.update(str(p.stat().st_size).encode())

    h.update(f"{name}_{sample_size}_{seed}".encode())

    return CACHE_DIR / f"{h.hexdigest()}.npz"


# ============================================================
# ANGULAR CAP COMPUTATION
# ============================================================

def compute_counts(
    X,
    Q,
    sample_size,
    query_block=64,
    database_block=32768,
    seed=42,
    progress=None,
):
    """
    Returns:
        counts: (number_of_queries, number_of_angles)
        indices: original query indices

    Counts are exact up to float32 similarity precision.
    """

    nq = Q.shape[0]
    nx = X.shape[0]

    rng = np.random.default_rng(seed)

    if sample_size >= nq:
        indices = np.arange(nq)
    else:
        indices = np.sort(
            rng.choice(nq, sample_size, replace=False)
        )

    # Normalize queries
    Q_selected = np.asarray(Q[indices], dtype=np.float32)

    q_norms = np.linalg.norm(Q_selected, axis=1, keepdims=True)

    if np.any(q_norms == 0):
        raise ValueError("Zero-norm query vectors found.")

    Q_selected /= q_norms

    thresholds = np.cos(np.deg2rad(ANGLES))

    counts = np.zeros(
        (len(indices), len(ANGLES)),
        dtype=np.int64
    )

    total_batches = (
        (len(indices) + query_block - 1) // query_block
    )

    total_batches *= (
        (nx + database_block - 1) // database_block
    )

    completed = 0

    for qi in range(0, len(indices), query_block):

        q_batch = Q_selected[qi:qi + query_block]

        local_counts = np.zeros(
            (len(q_batch), len(ANGLES)),
            dtype=np.int64
        )

        for xi in range(0, nx, database_block):

            xb = np.asarray(
                X[xi:xi + database_block],
                dtype=np.float32
            )

            # Normalize database vectors
            norms = np.linalg.norm(xb, axis=1, keepdims=True)

            if np.any(norms == 0):
                raise ValueError("Zero-norm database vectors found.")

            xb /= norms

            # Similarity matrix for this block only
            similarities = q_batch @ xb.T

            # Count points inside each angular cap
            for j, threshold in enumerate(thresholds):
                local_counts[:, j] += np.count_nonzero(
                    similarities >= threshold,
                    axis=1
                )

            completed += 1

            if progress is not None:
                progress.progress(completed / total_batches)

        counts[qi:qi + len(q_batch)] = local_counts

    return counts, indices


# ============================================================
# STREAMLIT INTERFACE
# ============================================================

st.set_page_config(
    page_title="Angular Cap Explorer",
    page_icon="📊",
    layout="wide"
)

st.title("Angular Cap Explorer")
st.caption("Explore angular neighborhood densities across datasets.")

# Sidebar
st.sidebar.header("Configuration")

available = [
    name for name, paths in DATASETS.items()
    if Path(paths["X"]).is_file() and Path(paths["Q"]).is_file()
]

if not available:
    st.error(
        "No datasets found. Update the DATASETS paths "
        "at the top of the program."
    )
    st.stop()

dataset = st.sidebar.selectbox(
    "Select Dataset",
    available
)

X, Q = load_dataset(dataset)

st.sidebar.markdown("---")

st.sidebar.write(f"**Database:** {X.shape[0]:,} vectors")
st.sidebar.write(f"**Queries:** {Q.shape[0]:,}")
st.sidebar.write(f"**Dimensions:** {X.shape[1]}")

angle = st.sidebar.selectbox(
    "Angular Cap",
    ANGLES,
    index=1,
    format_func=lambda x: f"{x}°"
)

sample_size = st.sidebar.number_input(
    "Number of queries",
    min_value=1,
    max_value=int(Q.shape[0]),
    value=min(1000, int(Q.shape[0])),
    step=100
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    value=42
)

st.sidebar.markdown("---")

if st.sidebar.button("Clear cached results"):
    for f in CACHE_DIR.glob("*.npz"):
        f.unlink()
    st.cache_resource.clear()
    st.rerun()

# ============================================================
# COMPUTATION / CACHE
# ============================================================

cache_path = get_cache_path(
    dataset,
    DATASETS[dataset]["X"],
    DATASETS[dataset]["Q"],
    sample_size,
    seed
)

if cache_path.exists():
    with np.load(cache_path) as data:
        counts = data["counts"]
        indices = data["indices"]

    st.sidebar.success("Loaded cached results.")

else:
    st.info(
        f"Computing angular cap counts for {sample_size:,} queries "
        f"against {X.shape[0]:,} database vectors..."
    )

    progress = st.progress(0)

    counts, indices = compute_counts(
        X,
        Q,
        sample_size,
        query_block=64,
        database_block=32768,
        seed=seed,
        progress=progress
    )

    np.savez_compressed(
        cache_path,
        counts=counts,
        indices=indices
    )

    progress.progress(1.0)
    st.success("Computation completed and cached!")

# ============================================================
# HISTOGRAM
# ============================================================

angle_idx = ANGLES.index(angle)

values = counts[:, angle_idx]

st.header(f"{dataset} — {angle}° Angular Cap")

# Statistics
c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Mean", f"{np.mean(values):,.2f}")
c2.metric("Median", f"{np.median(values):,.0f}")
c3.metric("Std Dev", f"{np.std(values):,.2f}")
c4.metric("P90", f"{np.percentile(values, 90):,.0f}")
c5.metric("P95", f"{np.percentile(values, 95):,.0f}")

c1, c2, c3 = st.columns(3)

c1.metric("Minimum", f"{np.min(values):,}")
c2.metric("Maximum", f"{np.max(values):,}")
c3.metric(
    "Mean Database Coverage",
    f"{np.mean(values) / X.shape[0] * 100:.5f}%"
)

st.markdown("---")

# Plot controls
left, right = st.columns(2)

with left:
    y_scale = st.selectbox(
        "Y-axis scale",
        ["Linear", "Logarithmic"]
    )

with right:
    bins = st.slider(
        "Histogram bins",
        min_value=10,
        max_value=100,
        value=50
    )

fig, ax = plt.subplots(figsize=(12, 5))

ax.hist(
    values,
    bins=bins,
    edgecolor="black",
    alpha=0.75
)

ax.set_xlabel("Number of database points inside angular cap")
ax.set_ylabel("Number of queries")
ax.set_title(
    f"{dataset}: Distribution of {angle}° Cap Population"
)

if y_scale == "Logarithmic":
    ax.set_yscale("log")

ax.grid(alpha=0.25)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# ALL ANGLES COMPARISON
# ============================================================

st.markdown("---")
st.header("Comparison Across Angular Caps")

fig, ax = plt.subplots(figsize=(12, 5))

for j, a in enumerate(ANGLES):
    ax.hist(
        counts[:, j],
        bins=bins,
        alpha=0.35,
        label=f"{a}°"
    )

ax.set_xlabel("Number of database points inside cap")
ax.set_ylabel("Number of queries")
ax.set_title(f"{dataset}: Angular Cap Population Distributions")
ax.legend(title="Angular Cap")
ax.grid(alpha=0.25)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# QUERY-LEVEL RESULTS
# ============================================================

st.markdown("---")
st.header("Per-Query Results")

df = pd.DataFrame(
    counts,
    columns=[f"{a}_deg" for a in ANGLES]
)

df.insert(0, "query_id", indices)

st.dataframe(
    df,
    use_container_width=True,
    height=350
)

st.download_button(
    "Download query counts (CSV)",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name=f"{dataset}_angular_cap_counts.csv",
    mime="text/csv"
)
