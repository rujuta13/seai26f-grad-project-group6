"""step4.py: streaming keep/discard decisions and drift warning for nightly results.

stream: a new row is kept when no earlier-known row (training rows plus the
rows already streamed) dominates it. This is the same Pareto test step1 uses.

drift: each new row is checked against the 80% interval that step2 predicts
from its flags. A row "misses" when any goal falls outside its interval. The
training data gives the expected miss rate, and a one-sided exact binomial
test on the running miss count raises the warning at the first row where the
misses are significantly too frequent.
"""
import math

import numpy as np

import step2
from step1 import _load, _goal_matrix

_MIN_ROWS = 10       # rows to see before any drift warning
_ALPHA = 0.01        # significance for the drift warning
_DEFAULT_MISS = 0.2  # fallback expected miss rate when training cannot calibrate


def stream(train_csv, rows) -> list[bool]:
    """Keep (True) or discard (False) each row, in arrival order.

    A row is kept when no training row or earlier streamed row dominates it
    (at least as good on every goal and strictly better on one).
    """
    train_rows, _, max_cols, min_cols = _load(train_csv)
    width = len(max_cols) + len(min_cols)
    if train_rows:
        ref = _goal_matrix(train_rows, max_cols, min_cols)
    else:
        ref = np.empty((0, width), dtype=float)

    decisions = []
    for r in rows:
        g = _goal_matrix([r], max_cols, min_cols)[0]
        if ref.shape[0] == 0:
            dominated = False
        else:
            ge = np.all(ref >= g, axis=1)
            gt = np.any(ref > g, axis=1)
            dominated = bool(np.any(ge & gt))
        decisions.append(not dominated)
        ref = np.vstack([ref, g[None, :]])
    return decisions


def _train_miss_rate(train_csv) -> float:
    """Leave-one-out share of training rows with any goal outside its interval."""
    _, _, X, Y, nn, half_width, k = step2._fit(train_csv)
    n = X.shape[0]
    if nn is None or n < 2 or k <= 0:
        return _DEFAULT_MISS

    _, idx = nn.kneighbors(X, n_neighbors=min(k + 1, n))
    misses = 0
    for i in range(n):
        keep = [int(j) for j in idx[i] if int(j) != i][:k]
        est = Y[keep].mean(axis=0)
        if np.any(np.abs(Y[i] - est) > half_width):
            misses += 1
    rate = misses / n
    return min(max(rate, 1e-3), 0.999)


def _binom_tail(m, n, p) -> float:
    """P(X >= m) for X ~ Binomial(n, p), computed exactly."""
    terms = [math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))
             for k in range(m, n + 1)]
    return math.fsum(terms)


def drift(train_csv, rows) -> int | None:
    """Index into `rows` of the first row where the results stop matching training.

    Returns None if no drift is detected.
    """
    if not rows:
        return None

    _, goals, _, _, _, _, _ = step2._fit(train_csv)
    p0 = _train_miss_rate(train_csv)

    misses = 0
    for i, r in enumerate(rows):
        pred = step2.guess(train_csv, r)
        outside = False
        for g in goals:
            _, lo, hi = pred[g]
            val = float(r[g])
            if not (lo <= val <= hi):
                outside = True
                break
        if outside:
            misses += 1

        n_seen = i + 1
        if n_seen >= _MIN_ROWS and misses > 0:
            if _binom_tail(misses, n_seen, p0) < _ALPHA:
                return i
    return None

