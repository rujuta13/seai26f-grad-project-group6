"""step7.py: choose the best flag set while benchmarking at most `budget` builds.

Method: budget-limited search over the blind rows. A first batch is spread
across the flag families from step1 (round-robin, seeded), so every family gets
a fair look. The remaining builds go one at a time to the unmeasured row with the
best predicted score, where the prediction is a k-nearest-neighbour mean of the
measured scores, plus a small bonus for rows far from anything measured. Goal
handling and normalisation reuse step1's _load, _input_matrix, _goal_matrix and
families. Passing `goal` restricts the search to that one goal.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors

from step1 import _load, _input_matrix, _goal_matrix, families

_INIT_DIVISOR = 3    # share of the budget spent on the family-spread first batch
_NEIGHBOURS = 5      # neighbours used to predict unmeasured rows
_EXPLORE_WEIGHT = 0.5


def choose(blind_csv, label, budget=30, goal=None) -> int:
    """Return the index of the best row found, benchmarking at most `budget` rows.

    blind_csv: MOOT csv whose goal cells are all '?'.
    label(i): returns the goals of row i as {goal column: value}. Called at most
              `budget` times.
    goal: optional goal column name; if given, only that goal is optimised.
    """
    rows, input_cols, max_cols, min_cols = _load(blind_csv)
    n = len(rows)
    if n == 0:
        raise ValueError("blind_csv has no rows to choose from")
    if budget < 1:
        raise ValueError("budget must be at least 1")

    if goal is not None:
        if goal in max_cols:
            max_cols, min_cols = [goal], []
        elif goal in min_cols:
            max_cols, min_cols = [], [goal]
        else:
            raise ValueError(f"unknown goal column: {goal!r}")
    if not (max_cols or min_cols):
        raise ValueError("blind_csv has no goal columns to optimise")

    budget = min(budget, n)

    X = _input_matrix(rows, input_cols)
    if X.shape[1] == 0:
        X = np.zeros((n, 1), dtype=float)

    measured = {}

    def measure(i):
        if i in measured:
            return
        if len(measured) >= budget:
            raise RuntimeError("benchmark budget exhausted")
        measured[i] = label(i)

    def scores():
        idxs = sorted(measured)
        G = _goal_matrix([measured[i] for i in idxs], max_cols, min_cols)
        mn = G.min(axis=0)
        mx = G.max(axis=0)
        span = np.where(mx > mn, mx - mn, 1.0)
        s = ((G - mn) / span).mean(axis=1)
        return idxs, s

    # Stage 1: spread the first batch across flag families, round-robin.
    if input_cols:
        fam = families(blind_csv)
    else:
        fam = [0] * n
    groups = {}
    for i, lab in enumerate(fam):
        groups.setdefault(lab, []).append(i)

    rng = np.random.default_rng(0)
    queues = []
    for lab in sorted(groups):
        members = list(groups[lab])
        rng.shuffle(members)
        queues.append(members)

    init_n = min(budget, max(1, budget // _INIT_DIVISOR))
    pos = 0
    while len(measured) < init_n:
        progressed = False
        for q in queues:
            if pos < len(q) and len(measured) < init_n:
                measure(q[pos])
                progressed = True
        if not progressed:
            break
        pos += 1

    # Stage 2: spend the rest of the budget on the most promising unmeasured rows.
    while len(measured) < budget:
        idxs, s = scores()
        unmeasured = [i for i in range(n) if i not in measured]
        k = min(_NEIGHBOURS, len(idxs))
        nn = NearestNeighbors(n_neighbors=k).fit(X[idxs])
        dist, nb = nn.kneighbors(X[unmeasured], n_neighbors=k)
        pred = s[nb].mean(axis=1)
        d = dist.mean(axis=1)
        d_max = float(d.max())
        d_norm = d / d_max if d_max > 0 else np.zeros_like(d)
        acq = pred + _EXPLORE_WEIGHT * d_norm
        measure(unmeasured[int(np.argmax(acq))])

    idxs, s = scores()
    return int(idxs[int(np.argmax(s))])

