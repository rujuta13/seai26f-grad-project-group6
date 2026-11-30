"""step1.py: flag-family clustering and best-row selection for the MOOT-format CSV."""

import csv

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def _load(path):
    """Return (input_names, input_matrix_cols, goal_names, goal_matrix, n_rows).

    Input columns are numeric where possible; non-numeric inputs are ordinal-encoded.
    Goals are returned sign-adjusted so that smaller is always better.
    """
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader if any(c.strip() for c in r)]

    input_idx, goal_idx, goal_sign, goal_names = [], [], [], []
    input_names = []
    for j, name in enumerate(header):
        if name.endswith("+"):
            goal_idx.append(j)
            goal_sign.append(-1.0)  # maximise -> negate so smaller is better
            goal_names.append(name)
        elif name.endswith("-"):
            goal_idx.append(j)
            goal_sign.append(1.0)   # minimise
            goal_names.append(name)
        elif name.endswith("X"):
            continue                # ignored column
        else:
            input_idx.append(j)
            input_names.append(name)

    n = len(raw)

    # Inputs: float where possible, otherwise ordinal-encode the column.
    X = np.zeros((n, len(input_idx)), dtype=float)
    for c, j in enumerate(input_idx):
        cells = [r[j] if j < len(r) else "" for r in raw]
        try:
            X[:, c] = [float(v) for v in cells]
        except ValueError:
            codes = {}
            for i, v in enumerate(cells):
                X[i, c] = codes.setdefault(v, len(codes))

    # Goals: numeric, sign-adjusted to minimisation.
    G = np.zeros((n, len(goal_idx)), dtype=float)
    for c, (j, s) in enumerate(zip(goal_idx, goal_sign)):
        cells = [r[j] if j < len(r) else "" for r in raw]
        G[:, c] = [float(v) * s for v in cells]

    return input_names, X, goal_names, G, n


def families(train_csv) -> list[int]:
    """Return one family (cluster) label per data row of train_csv, in file order.

    Clusters the input (flag) columns with k-means; k in 2..8 is chosen by
    silhouette score. Falls back to a single family when clustering is not
    meaningful.
    """
    _, X, _, _, n = _load(train_csv)
    if n == 0:
        return []

    unique_rows = np.unique(X, axis=0)
    n_unique = unique_rows.shape[0]
    if n_unique < 2:
        return [0] * n

    best_labels, best_score = None, -np.inf
    for k in range(2, min(8, n_unique) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=0)
        labels = km.fit_predict(X)
        if len(set(labels.tolist())) < 2:
            continue
        score = silhouette_score(X, labels)
        if score > best_score:
            best_score, best_labels = score, labels

    if best_labels is None:
        return [0] * n
    return [int(l) for l in best_labels]


def best(train_csv) -> list[int]:
    """Return row indices of the unusually good rows (best on all goals together).

    Rows are kept only if they are Pareto-optimal over all goals (no other row is
    at least as good on every goal and strictly better on one). If the front holds
    more than 5% of rows, the most balanced members (smallest normalised goal sum)
    are kept.
    """
    _, _, _, G, n = _load(train_csv)
    cap = int(0.05 * n)
    if n == 0 or G.shape[1] == 0 or cap == 0:
        return []

    # Pareto front (minimisation on all columns of G).
    on_front = np.ones(n, dtype=bool)
    for i in range(n):
        dominated = np.all(G <= G[i], axis=1) & np.any(G < G[i], axis=1)
        if dominated.any():
            on_front[i] = False
    front = np.flatnonzero(on_front)

    if len(front) > cap:
        F = G[front]
        lo, hi = F.min(axis=0), F.max(axis=0)
        rng = np.where(hi - lo > 0, hi - lo, 1.0)
        score = ((F - lo) / rng).sum(axis=1)
        order = np.argsort(score, kind="stable")
        front = front[order[:cap]]

    return sorted(int(i) for i in front)

