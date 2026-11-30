"""step9.py: flag benchmark results that look like glitches or unusual flag sets.

Method: each row gets a suspicion score that is the sum of three parts.
1. Flag unfamiliarity: the mean distance from the row's flags to its nearest
   training flag sets, divided by the typical leave-one-out neighbour distance
   inside the training data (at least 1, so binary flags do not blow up).
2. Goal implausibility: for each goal, how far the measured value is from the
   step2 neighbour estimate, in units of that goal's training standard
   deviation. The largest such gap is used.
3. Unreadable cells: a missing or non-numeric cell adds a large fixed penalty.
Rows with higher scores are more likely glitches, typos, or unlike anything in
train_csv. Loading, flag matrices and neighbour estimates are reused from
step1 and step2.
"""
import math

import numpy as np
from sklearn.neighbors import NearestNeighbors

import step2
from step1 import _load, _input_matrix

_K = 5               # neighbours used for flag unfamiliarity
_BAD_CELL = 1e9      # penalty for an unreadable cell
_SCALE_Q = 0.9       # quantile of training leave-one-out distances used as the scale


def _to_float(v):
    """Return v as a finite float, or None if it cannot be read as one."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def odd(train_csv, rows) -> list[float]:
    """One suspicion score per row in `rows`; higher means more likely a glitch or unusual."""
    rows = list(rows)
    if not rows:
        return []

    train_rows, input_cols, max_cols, min_cols = _load(train_csv)
    goals = list(max_cols) + list(min_cols)
    n_train = len(train_rows)
    m = len(rows)
    if n_train == 0:
        return [0.0] * m

    p = len(input_cols)

    # Read the new rows' flags; unreadable cells get a penalty and a neutral 0.
    penalty = np.zeros(m, dtype=float)
    Xr = np.zeros((m, p), dtype=float)
    for i, r in enumerate(rows):
        for j, c in enumerate(input_cols):
            v = _to_float(r.get(c))
            if v is None:
                penalty[i] += _BAD_CELL
                v = 0.0
            Xr[i, j] = v

    # 1. Flag unfamiliarity.
    flag_score = np.zeros(m, dtype=float)
    if p > 0:
        X = _input_matrix(train_rows, input_cols)
        k = min(_K, n_train)
        nn = NearestNeighbors(n_neighbors=k).fit(X)
        dist, _ = nn.kneighbors(Xr, n_neighbors=k)
        d = dist.mean(axis=1)

        # Typical distance of a training row to its other neighbours (self excluded).
        loo = np.zeros(n_train, dtype=float)
        if n_train > 1:
            kk = min(k + 1, n_train)
            dtr, idx = nn.kneighbors(X, n_neighbors=kk)
            for i in range(n_train):
                pairs = [float(dtr[i, t]) for t in range(kk) if int(idx[i, t]) != i][:k]
                loo[i] = float(np.mean(pairs)) if pairs else 0.0
        scale = max(float(np.quantile(loo, _SCALE_Q)), 1.0)
        flag_score = d / scale

    # 2. Goal implausibility against the step2 neighbour estimate.
    goal_score = np.zeros(m, dtype=float)
    if goals:
        Ytr = np.array(
            [[float(r[g]) for g in goals] for r in train_rows], dtype=float
        )
        sd = Ytr.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)

        for i, r in enumerate(rows):
            pred = step2.guess(train_csv, r)
            worst = 0.0
            for j, g in enumerate(goals):
                v = _to_float(r.get(g))
                if v is None:
                    # Goal cell is missing or unreadable: treat as a glitch.
                    penalty[i] += _BAD_CELL
                    continue
                est = pred[g][0]
                if not math.isfinite(est):
                    continue
                z = abs(v - est) / float(sd[j])
                worst = max(worst, z)
            goal_score[i] = worst

    total = penalty + flag_score + goal_score
    return [float(t) for t in total]

