import numpy as np


# How pure are all the clusters (sum of majority class count in each cluster / all points) - 1.0 is perfect
def purity_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    total_correct = 0
    for cluster_id in np.unique(y_pred):
        cluster_labels = y_true[y_pred == cluster_id]

        _, counts = np.unique(cluster_labels, return_counts=True)
        majority_class_count = counts.max() if len(counts) > 0 else 0

        total_correct += majority_class_count

    return total_correct / len(y_true)


# How many pairs of points have the same true and predicted labels (same label for both pairs) / all pairs - 1.0 is perfect
def rand_index(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    n = len(y_true)
    if n < 2:
        return 1.0

    a = 0
    b = 0

    for i in range(n):
        for j in range(i + 1, n):
            same_true = y_true[i] == y_true[j]
            same_pred = y_pred[i] == y_pred[j]

            if same_true and same_pred:
                a += 1
            elif not same_true and not same_pred:
                b += 1

    total_pairs = n * (n - 1) / 2
    return (a + b) / total_pairs
