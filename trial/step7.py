"""step7.py: pick a good flag set while benchmarking at most `budget` builds.

Inputs are known for every row of the blind file, but goal values are not.
Goals are measured one row at a time through `label`. The search does three
things:

1. Benchmarks a spread of rows chosen by farthest-point sampling over the
   standardised flags, so the first measurements cover the space.
2. Fits a random forest on the measured rows, predicting the normalised goals
   for every unmeasured row. The next row is the one with the best
   lower-confidence bound on the normalised goal sum, so it balances
   exploiting promising flags and exploring uncertain ones.
3. Returns the measured row with the smallest normalised goal sum. Its
   minimiser is always Pareto-optimal, and for one goal it is simply the best
   measured value.

If `goal` names one goal, only that goal is optimised.
"""

import csv
import math

import numpy as np
from sklearn.ensemble import RandomForestRegressor


_SEED = 0
_TREES = 100
_KAPPA = 1.0  # exploration weight in the lower-confidence bound


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _read_blind(blind_csv):
    """Return (raw rows, encoded input matrix, goal names, goal signs).

    Goal signs are -1 for '+' (maximise) and +1 for '-' (minimise), so that
    smaller is always better after multiplying by the sign.
    """
    with open(blind_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader if any(c.strip() for c in r)]

    input_idx = []
    goal_idx, goal_names, goal_sign = [], [], []
    for j, name in enumerate(header):
        if name.endswith("+"):
            goal_idx.append(j)
            goal_names.append(name)
            goal_sign.append(-1.0)
        elif name.endswith("-"):
            goal_idx.append(j)
            goal_names.append(name)
            goal_sign.append(1.0)
        elif name.endswith("X"):
            continue
        else:
            input_idx.append(j)

    n = len(raw)
    X = np.zeros((n, len(input_idx)), dtype=float)
    for c, j in enumerate(input_idx):
        cells = [r[j] if j < len(r) else "" for r in raw]
        try:
            X[:, c] = [float(v) for v in cells]
        except ValueError:
            codes = {}
            for i, v in enumerate(cells):
                X[i, c] = codes.setdefault(v, len(codes))
    return raw, X, goal_names, np.array(goal_sign, dtype=float)


def _targets(goal_names, goal):
    """Indices of the goal columns to optimise."""
    if goal is None:
        return list(range(len(goal_names)))
    for cand in (goal, goal + "+", goal + "-"):
        if cand in goal_names:
            return [goal_names.index(cand)]
    raise ValueError(f"unknown goal {goal!r}; goal columns are {goal_names}")


def _farthest(Z, labeled_idx, unl):
    """Unmeasured row farthest from every measured row."""
    D = np.linalg.norm(
        Z[unl][:, None, :] - Z[labeled_idx][None, :, :], axis=2
    ).min(axis=1)
    return int(unl[int(np.argmax(D))])


def _model_pick(Z, labeled, unl):
    """Unmeasured row with the best lower-confidence bound, or None if no model is usable."""
    good = sorted(i for i, v in labeled.items() if np.all(np.isfinite(v)))
    if len(good) < 3:
        return None

    Y = np.array([labeled[i] for i in good], dtype=float)
    m = Y.shape[1]
    lo = Y.min(axis=0)
    span = np.where(Y.max(axis=0) - lo > 0, Y.max(axis=0) - lo, 1.0)
    Yn = (Y - lo) / span  # normalised goals, roughly in [0, 1]

    rf = RandomForestRegressor(n_estimators=_TREES, random_state=_SEED, n_jobs=1)
    rf.fit(Z[good], Yn.ravel() if m == 1 else Yn)

    Zu = Z[unl]
    preds = np.stack(
        [e.predict(Zu).reshape(len(unl), m) for e in rf.estimators_]
    )  # shape (trees, candidates, goals)
    mean = preds.mean(axis=0)
    std = preds.std(axis=0)
    acq = mean.sum(axis=1) - _KAPPA * np.sqrt((std ** 2).sum(axis=1))
    return int(unl[int(np.argmin(acq))])


def _best_measured(labeled):
    """Measured row with the smallest normalised goal sum (missing goals count as worst)."""
    idx = sorted(labeled)
    Y = np.array([labeled[i] for i in idx], dtype=float)
    score = np.zeros(len(idx))
    for k in range(Y.shape[1]):
        col = Y[:, k]
        f = np.isfinite(col)
        if not f.any():
            score += np.inf
            continue
        lo, hi = col[f].min(), col[f].max()
        span = hi - lo if hi - lo > 0 else 1.0
        s = np.full(len(idx), np.inf)
        s[f] = (col[f] - lo) / span
        score += s
    return idx[int(np.argmin(score))]


def choose(blind_csv, label, budget=30, goal=None) -> int:
    """Return the index of the best flag set found using at most `budget` label() calls.

    blind_csv: MOOT-format csv whose goal cells are all '?'.
    label(i): returns the goal values of row i as a dict {goal column: value}.
    budget: maximum number of label() calls.
    goal: optional single goal column name to optimise alone.
    """
    raw, X, goal_names, sign = _read_blind(blind_csv)
    n = len(raw)
    if n == 0:
        raise ValueError("blind_csv has no data rows")
    if not goal_names:
        raise ValueError("blind_csv has no goal columns")
    if budget < 1:
        raise ValueError("budget must be at least 1")

    targets = _targets(goal_names, goal)
    t_sign = sign[targets]
    m = len(targets)

    labeled = {}  # row index -> sign-adjusted target goal vector (NaN where missing)
    calls = 0

    def measure(i):
        nonlocal calls
        if calls >= budget:
            raise RuntimeError(f"label budget of {budget} exhausted")
        calls += 1
        values = label(i)
        vec = np.empty(m, dtype=float)
        for k, t in enumerate(targets):
            v = _num(values.get(goal_names[t]))
            vec[k] = t_sign[k] * v if math.isfinite(v) else math.nan
        labeled[i] = vec

    # With no input columns every row is the same flag set: measure one and stop.
    if X.shape[1] == 0:
        measure(0)
        return 0

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd

    target_n = min(budget, n)
    n_init = min(target_n, max(3, target_n // 3))

    # Initial design: farthest-point sampling from a seeded random start.
    rng = np.random.default_rng(_SEED)
    cur = int(rng.integers(n))
    chosen = []
    dist = np.full(n, np.inf)
    while True:
        chosen.append(cur)
        dist = np.minimum(dist, np.linalg.norm(Z - Z[cur], axis=1))
        if len(chosen) >= n_init:
            break
        d = dist.copy()
        d[chosen] = -np.inf
        cur = int(np.argmax(d))
    for i in chosen:
        measure(i)

    # Adaptive phase: model-guided choice, falling back to diversity.
    while len(labeled) < target_n:
        unl = np.array([i for i in range(n) if i not in labeled], dtype=int)
        pick = _model_pick(Z, labeled, unl)
        if pick is None or pick in labeled:
            pick = _farthest(Z, sorted(labeled), unl)
        measure(pick)

    return _best_measured(labeled)

