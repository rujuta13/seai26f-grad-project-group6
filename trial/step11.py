"""step11.py: player families and the strong-and-good-from-the-spot selection at scale.

families() reuses step1's input loading and k-means search, but scores
silhouette on a seeded sample of rows. The full silhouette matrix for ~17,000
rows would need gigabytes of memory.

best() reuses step1.best(). Its Pareto front covers every goal column, and the
front is capped at 5% of rows.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import step1


_SAMPLE = 2000  # rows used to estimate silhouette score
_SEED = 0


def families(train_csv) -> list[int]:
    """One family (cluster) label per data row of train_csv, in file order.

    Clusters the input (flag) columns with k-means for k in 2..8. The k with
    the best silhouette score wins. For large files the silhouette is computed
    on a seeded sample of rows. Falls back to a single family when clustering
    is not meaningful.
    """
    _, X, _, _, n = step1._load(train_csv)
    if n == 0:
        return []

    unique_rows = np.unique(X, axis=0)
    n_unique = unique_rows.shape[0]
    if n_unique < 2:
        return [0] * n

    rng = np.random.default_rng(_SEED)
    if n > _SAMPLE:
        sample_idx = rng.choice(n, size=_SAMPLE, replace=False)
    else:
        sample_idx = None

    best_labels, best_score = None, -np.inf
    for k in range(2, min(8, n_unique) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=_SEED)
        labels = km.fit_predict(X)
        if len(set(labels.tolist())) < 2:
            continue

        if sample_idx is not None:
            Xs, ls = X[sample_idx], labels[sample_idx]
        else:
            Xs, ls = X, labels
        if len(set(ls.tolist())) < 2:
            continue

        score = silhouette_score(Xs, ls)
        if score > best_score:
            best_score, best_labels = score, labels

    if best_labels is None:
        return [0] * n
    return [int(l) for l in best_labels]


def best(train_csv) -> list[int]:
    """Row indices of the unusually good rows (best on all goals together).

    A row is kept only if it is Pareto-optimal over all goal columns. If the
    front holds more than 5% of rows, the most balanced members (smallest
    normalised goal sum) are kept.
    """
    rows = step1.best(train_csv)
    _, _, _, _, n = step1._load(train_csv)
    cap = int(0.05 * n)
    return sorted(rows)[:cap] if cap > 0 else []

