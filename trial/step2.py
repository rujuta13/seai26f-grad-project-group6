"""step2.py: guess the performance and CPU cost of a flag set before benchmarking.

Method: k-nearest-neighbour regression on the flag columns. The estimate is the
mean goal value of the k closest training rows. The interval is the estimate
plus or minus the 80th percentile of leave-one-out absolute residuals, measured
per goal on the training data. Fitted state is cached per training file.
"""
import functools

import numpy as np
from sklearn.neighbors import NearestNeighbors

from step1 import _load, _input_matrix

_K = 10          # neighbours used for the estimate
_LEVEL = 0.8     # nominal coverage of the low..high range


def _goal_names(max_cols, min_cols):
    return list(max_cols) + list(min_cols)


@functools.lru_cache(maxsize=8)
def _fit(train_csv):
    """Fit the neighbour model and calibrate interval widths once per file."""
    rows, input_cols, max_cols, min_cols = _load(train_csv)
    goals = _goal_names(max_cols, min_cols)
    X = _input_matrix(rows, input_cols)
    Y = np.array([[float(r[g]) for g in goals] for r in rows], dtype=float)
    n = X.shape[0]

    if n == 0:
        return input_cols, goals, X, Y, None, None, 0

    if n < 3:
        # Too little data for neighbours: use the training mean and range.
        return input_cols, goals, X, Y, None, np.zeros(len(goals)), 0

    k = min(_K, n - 1)
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X)

    # Leave-one-out residuals on the training rows, used to size the interval.
    _, idx = nn.kneighbors(X, n_neighbors=min(k + 1, n))
    preds = np.empty_like(Y)
    for i in range(n):
        keep = [int(j) for j in idx[i] if int(j) != i][:k]
        preds[i] = Y[keep].mean(axis=0)
    resid = np.abs(Y - preds)
    half_width = np.quantile(resid, _LEVEL, axis=0)

    return input_cols, goals, X, Y, nn, half_width, k


def guess(train_csv, row) -> dict[str, tuple[float, float, float]]:
    """Estimate every goal for a flag set given as a row of input columns.

    `row` has its goal columns removed. Returns {goal: (estimate, low, high)}
    where low..high is the range the true value is fairly sure to fall in.
    """
    input_cols, goals, X, Y, nn, half_width, k = _fit(train_csv)

    if Y.shape[0] == 0:
        return {g: (0.0, float("-inf"), float("inf")) for g in goals}

    if nn is None:
        # Fallback for tiny training sets: mean and full observed range.
        est = Y.mean(axis=0)
        lo = Y.min(axis=0)
        hi = Y.max(axis=0)
        return {
            g: (float(est[j]), float(lo[j]), float(hi[j]))
            for j, g in enumerate(goals)
        }

    x = np.array(
        [[float(row.get(c, 0.0)) for c in input_cols]], dtype=float
    )
    _, idx = nn.kneighbors(x, n_neighbors=k)
    est = Y[idx[0]].mean(axis=0)

    low = est - half_width
    high = est + half_width
    low = np.minimum(low, est)
    high = np.maximum(high, est)

    return {
        g: (float(est[j]), float(low[j]), float(high[j]))
        for j, g in enumerate(goals)
    }

