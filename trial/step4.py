"""step4.py: streaming keep/drop decisions and drift warnings for nightly results."""

import csv
import math

import numpy as np

import step3


_W = 20          # block size for drift checks
_Q = 0.95        # quantile of leave-one-out distances used as the flag threshold
_CACHE = {}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _state(train_csv):
    if train_csv in _CACHE:
        return _CACHE[train_csv]

    with open(train_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader if any(c.strip() for c in r)]
    n = len(raw)

    inputs, goals = [], []  # inputs: (name, j); goals: (name, j, sign)
    for j, name in enumerate(header):
        if name.endswith("+"):
            goals.append((name, j, -1.0))   # maximise -> negate
        elif name.endswith("-"):
            goals.append((name, j, 1.0))    # minimise
        elif name.endswith("X"):
            continue
        else:
            inputs.append((name, j))

    # Input encoding, identical in spirit to step1: numeric if possible, else ordinal codes.
    k = len(inputs)
    X = np.zeros((n, k), dtype=float)
    encoders = []  # (name, codes-dict or None)
    for c, (name, j) in enumerate(inputs):
        cells = [r[j] if j < len(r) else "" for r in raw]
        try:
            X[:, c] = [float(v) for v in cells]
            encoders.append((name, None))
        except ValueError:
            codes = {}
            for i, v in enumerate(cells):
                X[i, c] = codes.setdefault(v, len(codes))
            encoders.append((name, codes))

    # Standardise inputs with training statistics.
    if n > 0 and k > 0:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
    else:
        mu = np.zeros(k)
        sd = np.ones(k)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd

    # Flag threshold: quantile of each training row's nearest-other-row distance.
    if n >= 2 and k > 0:
        sq = (Z * Z).sum(axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
        D = np.sqrt(D2)
        np.fill_diagonal(D, np.inf)
        loo = D.min(axis=1)
        thr = float(np.quantile(loo, _Q))
    elif n >= 2:
        thr = 0.0  # no inputs: every row matches every other row
    else:
        thr = math.inf
    thr = max(thr, 1e-9)

    # Goal data.
    gv = {}
    gmin_rows = []
    gcols = []
    for name, j, sign in goals:
        vals = np.array(
            [_num(r[j]) if j < len(r) else math.nan for r in raw], dtype=float
        )
        gv[name] = vals[np.isfinite(vals)]
        gcols.append(sign * vals)
    if goals and n:
        G = np.column_stack(gcols)
        G = G[np.all(np.isfinite(G), axis=1)]
    else:
        G = np.zeros((0, len(goals)))

    state = {
        "inputs": encoders,
        "mu": mu,
        "sd": sd,
        "Z": Z,
        "thr": thr,
        "n": n,
        "goals": goals,
        "gv": gv,
        "ref": G,  # sign-adjusted (smaller is better) training goal vectors
    }
    _CACHE[train_csv] = state
    return state


def _encode_row(row, encoders):
    x = np.zeros(len(encoders), dtype=float)
    for c, (name, codes) in enumerate(encoders):
        value = row.get(name)
        if codes is None:
            v = _num(value)
            x[c] = 0.0 if math.isnan(v) else v
        else:
            x[c] = codes.get("" if value is None else str(value), -1.0)
    return x


def _block_drifted(state, flags, goal_vals):
    if flags and np.mean(flags) > 0.5:
        return True
    for name, _, _ in state["goals"]:
        vals = np.asarray(goal_vals[name], dtype=float)
        train_vals = state["gv"][name]
        if vals.size >= 5 and train_vals.size >= 5:
            if not step3.same(vals, train_vals):
                return True
    return False


def stream(train_csv, rows) -> list[bool]:
    """Keep a row if no earlier-known row (training or previously streamed) dominates it."""
    state = _state(train_csv)
    goals = state["goals"]
    m = len(goals)
    ref = state["ref"].copy()
    out = []
    for row in rows:
        if m == 0:
            out.append(False)
            continue
        g = np.array([sign * _num(row.get(name)) for name, _, sign in goals], dtype=float)
        if not np.all(np.isfinite(g)):
            out.append(False)
            continue
        if ref.shape[0] == 0:
            keep = True
        else:
            dominated = np.any(np.all(ref <= g, axis=1) & np.any(ref < g, axis=1))
            keep = not bool(dominated)
        out.append(bool(keep))
        ref = np.vstack([ref, g[None, :]])
    return out


def drift(train_csv, rows) -> int | None:
    """Warn at the first block of recent rows whose inputs or goals no longer match training."""
    state = _state(train_csv)
    n = state["n"]
    if n == 0:
        return None

    Z, mu, sd, thr = state["Z"], state["mu"], state["sd"], state["thr"]
    goals = state["goals"]
    flags = []
    goal_vals = {name: [] for name, _, _ in goals}

    for i, row in enumerate(rows):
        x = _encode_row(row, state["inputs"])
        z = (x - mu) / sd
        if Z.shape[1] == 0:
            d = 0.0
        else:
            d = float(np.sqrt(((Z - z) ** 2).sum(axis=1)).min())
        flags.append(d > thr)

        for name, _, _ in goals:
            v = _num(row.get(name))
            if math.isfinite(v):
                goal_vals[name].append(v)

        if len(flags) == _W:
            if _block_drifted(state, flags, goal_vals):
                return i
            flags = []
            goal_vals = {name: [] for name, _, _ in goals}

    if len(flags) >= max(5, _W // 2):
        if _block_drifted(state, flags, goal_vals):
            return len(rows) - 1
    return None

