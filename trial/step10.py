"""step10.py: race our tuner and guesser against standard rivals on test_csv.

Every score is lower-is-better. Each goal is sign-adjusted so smaller is better,
then min-max scaled over the test rows, so a row's tuner score is the sum of its
scaled goals (0 is best on every goal).

Keys returned:
- "ours": step7.choose with the test rows as the blind pool and budget
  min(30, number of test rows). Score is the scaled goal sum of the chosen row.
- "random_search": the best row among a seeded random sample of the same size.
- "forest_tuner": a greedy scikit-learn random forest tuner with the same
  budget. The Python standard library has no tuner, so this is the closest
  off-the-shelf rival.
- "guesser": step2.guess point estimates. Score is the mean absolute error per
  goal, divided by the training standard deviation of that goal, then averaged.
- "forest_regressor": an off-the-shelf scikit-learn random forest trained on
  the same training rows, scored the same way as "guesser".
"""

import csv
import math
import os
import tempfile

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import step1
import step2
import step7


_BUDGET = 30
_SEED = 0
_FOREST_TREES = 100
_FOREST_START = 10
_KEYS = ["ours", "random_search", "forest_tuner", "guesser", "forest_regressor"]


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


def _pad(r, k):
    r = list(r)
    return (r + [""] * (k - len(r)))[:k]


def _write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _scaled_mae(pred, actual, sd):
    return float(np.mean(np.abs(pred - actual) / sd))


def _forest_search(X, S, budget):
    """Greedy tuner: random start, then repeatedly measure the forest's predicted best unmeasured row."""
    n = X.shape[0]
    rs = np.random.default_rng(_SEED)
    start = min(_FOREST_START, budget)
    measured = [int(i) for i in rs.choice(n, size=start, replace=False)]
    unseen = set(range(n)) - set(measured)
    while len(measured) < budget and unseen:
        idx = np.array(sorted(set(measured)), dtype=int)
        rf = RandomForestRegressor(
            n_estimators=_FOREST_TREES, random_state=_SEED, n_jobs=1
        )
        rf.fit(X[idx], S[idx])
        cand = np.array(sorted(unseen), dtype=int)
        pred = rf.predict(X[cand])
        nxt = int(cand[int(np.argmin(pred))])
        measured.append(nxt)
        unseen.discard(nxt)
    return float(S[np.array(measured, dtype=int)].min())


def race(train_csv, test_csv) -> dict[str, float]:
    """Score our tuner and guesser against standard rivals on test_csv (lower is better)."""
    header, train_raw = _read(train_csv)
    _, test_raw = _read(test_csv)
    k = len(header)
    train_raw = [_pad(r, k) for r in train_raw]
    test_raw = [_pad(r, k) for r in test_raw]
    n_test = len(test_raw)

    goal_cols = [j for j, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    input_cols = [
        j for j, h in enumerate(header)
        if not (h.endswith("+") or h.endswith("-") or h.endswith("X"))
    ]
    input_names = [header[j] for j in input_cols]

    if n_test == 0 or not train_raw or not goal_cols:
        return {key: math.nan for key in _KEYS}

    goal_set = set(goal_cols)

    with tempfile.TemporaryDirectory() as tmp:
        # One combined file so training and test rows share the same input encoding.
        combined = os.path.join(tmp, "combined.csv")
        _write(combined, header, train_raw + test_raw)
        _, X_all, gnames, G_all, _ = step1._load(combined)
        n_tr = len(train_raw)
        X_tr, X_te = X_all[:n_tr], X_all[n_tr:]
        G_tr, G_te = G_all[:n_tr], G_all[n_tr:]
        if X_te.shape[1] == 0:
            X_tr = np.zeros((n_tr, 1))
            X_te = np.zeros((n_test, 1))

        # Scaled goal sum for each test row (lower is better).
        lo = G_te.min(axis=0)
        hi = G_te.max(axis=0)
        rng = np.where(hi - lo > 0, hi - lo, 1.0)
        S = ((G_te - lo) / rng).sum(axis=1)

        budget = min(_BUDGET, n_test)

        # Ours: step7 tuner on a blind copy of the test file.
        blind = os.path.join(tmp, "blind.csv")
        blind_rows = [
            ["?" if j in goal_set else c for j, c in enumerate(r)] for r in test_raw
        ]
        _write(blind, header, blind_rows)

        def label(i):
            return {header[j]: _num(test_raw[i][j]) for j in goal_cols}

        pick = step7.choose(blind, label, budget=budget)
        ours = float(S[pick])

        # Random search with the same budget.
        rs = np.random.default_rng(_SEED)
        picks = rs.choice(n_test, size=budget, replace=False)
        random_score = float(S[picks].min())

        # Off-the-shelf greedy forest tuner with the same budget.
        forest_score = _forest_search(X_te, S, budget)

        # Prediction race: error scale from training goal spread.
        sd = G_tr.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)

        # Off-the-shelf regressor on the same training rows.
        rf = RandomForestRegressor(
            n_estimators=_FOREST_TREES, random_state=_SEED, n_jobs=1
        )
        rf.fit(X_tr, G_tr)
        pred_rf = np.asarray(rf.predict(X_te), dtype=float).reshape(n_test, -1)
        regressor_err = _scaled_mae(pred_rf, G_te, sd)

        # Our guesser (step2), goals sign-adjusted to match G_te.
        sign = np.array([-1.0 if g.endswith("+") else 1.0 for g in gnames])
        Pg = np.zeros((n_test, len(gnames)), dtype=float)
        for i, r in enumerate(test_raw):
            row = {name: r[j] for name, j in zip(input_names, input_cols)}
            est = step2.guess(train_csv, row)
            for c, g in enumerate(gnames):
                Pg[i, c] = sign[c] * est[g][0]
        guesser_err = _scaled_mae(Pg, G_te, sd)

    return {
        "ours": ours,
        "random_search": random_score,
        "forest_tuner": forest_score,
        "guesser": guesser_err,
        "forest_regressor": regressor_err,
    }

