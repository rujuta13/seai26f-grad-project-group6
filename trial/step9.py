"""step9.py: flag suspicious benchmark rows and unusual flag sets.

`odd(train_csv, rows)` gives each row a suspicion score. Higher means more
likely a glitch, a typo, or unlike anything in the training file. The score
has two parts, added together:

1. Input novelty. The distance from the row's flags to its nearest training
   row, scaled by the 95th percentile of each training row's distance to its
   nearest other training row. Numeric flags are standardised with training
   statistics. Categorical flags count one unit per mismatch, and a value never
   seen in training always mismatches. A missing numeric flag adds a fixed
   penalty.
2. Goal outlierness. For each goal, the robust z-score of the row's value
   against the training median and MAD (falling back to the standard deviation
   when the MAD is zero). The largest z over all goals is divided by 3, so
   that a typical 3-sigma outlier adds about 1. A missing or non-numeric goal
   counts as an extreme outlier.

The scores are heuristics, not probabilities. They rank rows; they do not
prove a row is wrong.
"""

import csv
import math

import numpy as np


_EPS = 1e-12
_CAP = 1e6          # ceiling for any single distance or z-score
_MISSING_D2 = 16.0  # squared-distance penalty for a missing numeric flag
_BAD_Z = 1e3        # z-score assigned to a missing or non-numeric goal
_SAME_Z = 10.0      # z-score when a constant training goal is exceeded


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _read(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader if any(c.strip() for c in r)]
    return header, raw


def _schema(header):
    inputs, goals = [], []
    for j, name in enumerate(header):
        if name.endswith("+") or name.endswith("-"):
            goals.append((name, j))
        elif name.endswith("X"):
            continue
        else:
            inputs.append((name, j))
    return inputs, goals


def _goal_scale(vals):
    """Median and robust scale (MAD, else std, else 0) of finite training goal values."""
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    if mad > _EPS:
        return med, mad
    sd = float(vals.std())
    return med, (sd if sd > _EPS else 0.0)


def _goal_z(v, med, s):
    if not math.isfinite(v):
        return _BAD_Z
    if s > 0:
        return min(abs(v - med) / s, _CAP)
    return 0.0 if abs(v - med) <= 1e-12 * max(1.0, abs(med)) else _SAME_Z


def odd(train_csv, rows) -> list[float]:
    """One suspicion score per row in `rows` (goals included); higher is odder."""
    rows = list(rows)
    if not rows:
        return []

    header, raw = _read(train_csv)
    n = len(raw)
    if n == 0:
        # No reference data: nothing can be judged unlike it.
        return [0.0] * len(rows)

    inputs, goals = _schema(header)
    m = len(rows)

    # Input encoding: numeric if every training cell is a finite float,
    # otherwise categorical with codes learned from training.
    num_cols = []   # (name, mu, sd, train_z)
    cat_cols = []   # (name, codes, train_codes)
    for name, j in inputs:
        cells = [r[j] if j < len(r) else "" for r in raw]
        try:
            vals = np.array([float(v) for v in cells], dtype=float)
            if not np.all(np.isfinite(vals)):
                raise ValueError
        except ValueError:
            codes = {}
            tc = np.array([codes.setdefault(v, len(codes)) for v in cells], dtype=float)
            cat_cols.append((name, codes, tc))
            continue
        mu = float(vals.mean())
        sd = float(vals.std())
        sd = sd if sd > _EPS else 1.0
        num_cols.append((name, mu, sd, (vals - mu) / sd))

    # Distances from each query row to each training row (squared, summed over flags).
    D2q = np.zeros((m, n))
    for name, mu, sd, tz in num_cols:
        v = np.array([_num(row.get(name)) for row in rows], dtype=float)
        miss = ~np.isfinite(v)
        zq = np.where(miss, 0.0, (np.where(miss, mu, v) - mu) / sd)
        D2q += (zq[:, None] - tz[None, :]) ** 2
        D2q[miss, :] += _MISSING_D2
    for name, codes, tc in cat_cols:
        qc = np.array(
            [codes.get("" if row.get(name) is None else str(row.get(name)), -1.0)
             for row in rows],
            dtype=float,
        )
        D2q += (qc[:, None] != tc[None, :]).astype(float)

    d_query = np.sqrt(D2q.min(axis=1)) if (num_cols or cat_cols) else np.zeros(m)

    # Reference scale: 95th percentile of each training row's nearest-other-row distance.
    if n >= 2 and (num_cols or cat_cols):
        D2t = np.zeros((n, n))
        for _, _, _, tz in num_cols:
            D2t += (tz[:, None] - tz[None, :]) ** 2
        for _, _, tc in cat_cols:
            D2t += (tc[:, None] != tc[None, :]).astype(float)
        np.fill_diagonal(D2t, np.inf)
        loo = np.sqrt(D2t.min(axis=1))
        scale = float(np.quantile(loo, 0.95))
    else:
        scale = 1.0
    scale = max(scale, _EPS)

    novelty = np.where(d_query <= _EPS, 0.0, np.minimum(d_query / scale, _CAP))

    # Goal outlierness: worst robust z over all goals.
    goal_z = np.zeros(m)
    for name, j in goals:
        train_vals = np.array(
            [_num(r[j]) if j < len(r) else math.nan for r in raw], dtype=float
        )
        train_vals = train_vals[np.isfinite(train_vals)]
        if train_vals.size == 0:
            continue
        med, s = _goal_scale(train_vals)
        for i, row in enumerate(rows):
            z = _goal_z(_num(row.get(name)), med, s)
            if z > goal_z[i]:
                goal_z[i] = z

    score = novelty + goal_z / 3.0
    score = np.where(np.isfinite(score), score, _CAP)
    return [float(s) for s in score]

