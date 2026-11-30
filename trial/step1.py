"""step1.py: flag-family clustering and best-flag-set selection.

No earlier step modules were available to import from, so the shared CSV
loading and feature helpers are defined here.
"""
import csv
import math

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def _load(path):
    """Read a MOOT csv and split its columns into inputs and goals.

    Returns (rows, input_cols, max_cols, min_cols). Columns ending in "X" are
    ignored, "+" columns are maximised, "-" columns are minimised, and every
    other column is an input.
    """
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = [dict(r) for r in reader]

    inputs, max_cols, min_cols = [], [], []
    for c in cols:
        if c.endswith("X"):
            continue
        if c.endswith("+"):
            max_cols.append(c)
        elif c.endswith("-"):
            min_cols.append(c)
        else:
            inputs.append(c)
    return rows, inputs, max_cols, min_cols


def _input_matrix(rows, input_cols):
    return np.array([[float(r[c]) for c in input_cols] for r in rows], dtype=float)


def _goal_matrix(rows, max_cols, min_cols):
    """Goals as a matrix where larger is always better (min goals negated)."""
    data = []
    for r in rows:
        vals = [float(r[c]) for c in max_cols] + [-float(r[c]) for c in min_cols]
        data.append(vals)
    return np.array(data, dtype=float)


def families(train_csv) -> list[int]:
    """Cluster the flag combinations into families.

    Uses k-means on the input (flag) columns. The number of clusters is chosen
    from 3..8 by silhouette score. Returns one label per data row, in file order.
    """
    rows, input_cols, _, _ = _load(train_csv)
    X = _input_matrix(rows, input_cols)
    n = X.shape[0]
    if n == 0:
        return []

    best_k, best_labels, best_score = None, None, -math.inf
    for k in range(3, min(8, n - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=0)
        labels = km.fit_predict(X)
        if len(set(labels.tolist())) < 2:
            continue
        score = silhouette_score(X, labels)
        if score > best_score:
            best_k, best_labels, best_score = k, labels, score

    if best_labels is None:
        # Too few rows for a meaningful silhouette search: one family.
        return [0] * n
    return [int(l) for l in best_labels]


def best(train_csv) -> list[int]:
    """Return indices of the unusually good rows.

    A row is good if no other row is at least as good on every goal and
    strictly better on at least one (the Pareto front). If the front holds
    more than 5% of rows, the front is ranked by mean min-max-normalised goal
    value and cut to the top 5%. Indices are returned best first.
    """
    rows, _, max_cols, min_cols = _load(train_csv)
    G = _goal_matrix(rows, max_cols, min_cols)
    n = G.shape[0]
    if n == 0 or G.shape[1] == 0:
        return []

    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        ge = np.all(G >= G[i], axis=1)
        gt = np.any(G > G[i], axis=1)
        dominated[i] = np.any(ge & gt)
    front = np.flatnonzero(~dominated)

    mn = G.min(axis=0)
    mx = G.max(axis=0)
    span = np.where(mx > mn, mx - mn, 1.0)
    score = ((G - mn) / span).mean(axis=1)

    cap = int(math.floor(0.05 * n))
    if cap <= 0:
        return []
    order = front[np.argsort(-score[front], kind="stable")]
    return [int(i) for i in order[:cap]]

