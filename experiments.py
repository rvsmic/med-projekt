import time

import matplotlib.pyplot as plt
import numpy as np
from pyclustering.cluster.rock import rock as LibRock

from metrics import purity_score, rand_index
from rock import ROCK


def run_performance_experiment(
    X, y, k, theta, dataset_name, out_path="results/performance.png"
):
    print(f"\n--- Running performance experiment on {dataset_name} ---")
    sizes = [0.1, 0.25, 0.5, 0.75, 1.0]
    n_total = len(X)

    execution_times = []
    actual_sizes = []

    for size in sizes:
        subset_size = int(n_total * size)
        subset_X = X[:subset_size]

        rock = ROCK(k=k, theta=theta)
        start_time = time.time()
        rock.fit_predict(subset_X)
        elapsed = time.time() - start_time

        execution_times.append(elapsed)
        actual_sizes.append(subset_size)
        print(f"Size: {subset_size}/{n_total} | Time: {elapsed:.2f}s")

    plt.figure()
    plt.plot(actual_sizes, execution_times, marker="o", linestyle="-", color="b")
    plt.xlabel("Number of records")
    plt.ylabel("Execution Time (seconds)")
    plt.title(f"Performance vs Data Size ({dataset_name})")
    plt.grid(True)
    plt.savefig(out_path)
    print(f"Plot saved to {out_path}")


def run_theta_experiment(
    X,
    y,
    k,
    dataset_name,
    out_path="results/theta_impact.png",
):
    print(f"\n--- Running theta experiment on {dataset_name} ---")
    thetas = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]

    purities = []
    rand_indices = []

    for theta in thetas:
        rock = ROCK(k=k, theta=theta)
        start_time = time.time()
        y_pred = rock.fit_predict(X)
        elapsed = time.time() - start_time

        p = purity_score(y, y_pred)
        ri = rand_index(y, y_pred)

        purities.append(p)
        rand_indices.append(ri)
        print(
            f"Theta: {theta} | Purity: {p:.3f} | Rand Index: {ri:.3f} | Time: {elapsed:.2f}s"
        )

    plt.figure()
    plt.plot(thetas, purities, marker="o", label="Purity")
    plt.plot(thetas, rand_indices, marker="s", label="Rand Index")
    plt.xlabel("Theta (Threshold)")
    plt.ylabel("Score")
    plt.title(f"Impact of Theta on Clustering Quality ({dataset_name})")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_path)
    print(f"Plot saved to {out_path}")


def run_quality_experiment(X, y, k, theta, dataset_name):
    print(
        f"\n--- Running quality experiment on {dataset_name} (k={k}, theta={theta}) ---"
    )
    rock = ROCK(k=k, theta=theta)
    start_time = time.time()
    y_pred = rock.fit_predict(X)
    elapsed = time.time() - start_time

    p = purity_score(y, y_pred)
    ri = rand_index(y, y_pred)

    print(f"Execution Time: {elapsed:.2f}s")
    print(f"Purity: {p:.4f}")
    print(f"Rand Index: {ri:.4f}")

    print("Cluster sizes:")
    _, counts = np.unique(y_pred, return_counts=True)
    sizes, size_counts = np.unique(counts, return_counts=True)
    for size, count in zip(sizes, size_counts):
        print(f"Size {size} records: {count} cluster(s)")

    return p, ri


def run_library_experiment(
    X,
    y,
    k,
    theta,
    dataset_name,
):
    print(
        f"\n--- Running pyclustering experiment on {dataset_name} (k={k}, theta={theta}) ---"
    )

    # pyclustering requires dense vectors of equal length
    max_item = max(max(t) for t in X if t) if X else 0
    list_X = []
    for t in X:
        vector = [0.0] * (max_item + 1)
        for item in t:
            vector[item] = 1.0
        list_X.append(vector)

    start_time = time.time()
    lib_rock = LibRock(data=list_X, number_clusters=k, eps=theta, ccore=False)
    lib_rock.process()
    elapsed_lib = time.time() - start_time

    # pyclustering returns a list of clusters (where each cluster is a list of point indices)
    clusters = lib_rock.get_clusters()
    y_pred_lib = np.zeros(len(X), dtype=int)
    for cluster_id, cluster_indices in enumerate(clusters):
        for idx in cluster_indices:
            y_pred_lib[idx] = cluster_id

    purity_lib = purity_score(y, y_pred_lib)
    rand_index_lib = rand_index(y, y_pred_lib)

    print(f"Execution Time: {elapsed_lib:.2f}s")
    print(f"Purity: {purity_lib:.4f}")
    print(f"Rand Index: {rand_index_lib:.4f}")

    print("Cluster sizes:")
    _, counts = np.unique(y_pred_lib, return_counts=True)
    sizes, size_counts = np.unique(counts, return_counts=True)
    for size, count in zip(sizes, size_counts):
        print(f"Size {size} records: {count} cluster(s)")
