"""step10.py: race our tuner and guesser against standard rivals on test_csv.

Tuner race: each method may benchmark the same number of test builds (blind
pool, goals revealed only when measured). Our method is step7.choose. The
rivals are uniform random search and a scikit-learn random-forest surrogate
tuner that fits the measured builds and benchmarks the build it predicts
best. Every tuner is scored by the mean min-max-normalised goal value of the
build it returns, measured on the full test set (higher is better).

Guesser race: our step2 neighbour estimate against an off-the-shelf
random-forest regressor, both predicting every goal of each test row from its
flags. Scored as the negative mean absolute error, scaled by each goal's test
range (higher is better).
"""
import csv
import os
import tempfile

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import step2
import step7
from step1 import _load, _input_matrix, _goal_matrix

_BUDGET = 30          # benchmarks each tuner may spend on the test pool
_SEED = 0
_FOREST_TREES = 200


def _normalised_score(G):
    """Mean min-max-normalised goal value per row (larger is better)."""
    mn = G.min(axis=0)
    mx = G.max(axis=0)
    span = np.where(mx > mn, mx - mn, 1.0)
    return ((G - mn) / span).mean(axis=1)


def _write_blind(test_csv, directory):
    """Copy test_csv with every goal cell replaced by '?'. Returns the new path."""
    with open(test_csv, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    goal_cols = [c for c in cols if c.endswith("+") or c.endswith("-")]
    path = os.path.join(directory, "blind.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            out = dict(r)
            for c in goal_cols:
                out[c] = "?"
            writer.writerow(out)
    return path


def _random_pick(G, budget, rng):
    n = G.shape[0]
    idx = rng.choice(n, size=budget, replace=False)
    s = _normalised_score(G[idx])
    return int(idx[int(np.argmax(s))])


def _forest_pick(X, G, budget, rng):
    """Off-the-shelf surrogate tuner: random-forest prediction picks each next build."""
    n = X.shape[0]
    init = min(budget, max(2, budget // 3))
    measured = [int(i) for i in rng.choice(n, size=init, replace=False)]
    measured_set = set(measured)
    while len(measured) < budget:
        s = _normalised_score(G[measured])
        model = RandomForestRegressor(n_estimators=_FOREST_TREES, random_state=_SEED)
        model.fit(X[measured], s)
        unmeasured = np.array([i for i in range(n) if i not in measured_set])
        pred = model.predict(X[unmeasured])
        nxt = int(unmeasured[int(np.argmax(pred))])
        measured.append(nxt)
        measured_set.add(nxt)
    s = _normalised_score(G[measured])
    return measured[int(np.argmax(s))]


def _race_tuners(test_csv):
    test_rows, input_cols, max_cols, min_cols = _load(test_csv)
    n = len(test_rows)
    G = _goal_matrix(test_rows, max_cols, min_cols)
    X = _input_matrix(test_rows, input_cols)
    if X.shape[1] == 0:
        X = np.zeros((n, 1), dtype=float)
    goals = list(max_cols) + list(min_cols)
    budget = min(_BUDGET, n)
    rng = np.random.default_rng(_SEED)

    def label(i):
        return {c: float(test_rows[i][c]) for c in goals}

    final = _normalised_score(G)
    results = {}

    with tempfile.TemporaryDirectory() as tmp:
        blind = _write_blind(test_csv, tmp)
        pick_ours = step7.choose(blind, label, budget=budget)
    results["ours"] = float(final[pick_ours])

    results["random_search"] = float(final[_random_pick(G, budget, rng)])
    results["forest_tuner"] = float(final[_forest_pick(X, G, budget, rng)])
    return results


def _race_guessers(train_csv, test_csv):
    test_rows, test_inputs, test_max, test_min = _load(test_csv)
    train_rows, train_inputs, train_max, train_min = _load(train_csv)
    goals = list(test_max) + list(test_min)

    Yte = np.array([[float(r[g]) for g in goals] for r in test_rows], dtype=float)
    span = Yte.max(axis=0) - Yte.min(axis=0)
    span = np.where(span > 0, span, 1.0)

    # Our guesser: step2 neighbour estimate for each test row's flags.
    P_ours = np.array(
        [[step2.guess(train_csv, r)[g][0] for g in goals] for r in test_rows],
        dtype=float,
    )

    # Off-the-shelf rival: random forest regressor on the same flags.
    Xtr = _input_matrix(train_rows, train_inputs)
    Ytr = np.array([[float(r[g]) for g in goals] for r in train_rows], dtype=float)
    Xte = _input_matrix(test_rows, train_inputs)
    if Xtr.shape[1] == 0:
        Xtr = np.zeros((len(train_rows), 1), dtype=float)
        Xte = np.zeros((len(test_rows), 1), dtype=float)
    forest = RandomForestRegressor(n_estimators=_FOREST_TREES, random_state=_SEED)
    forest.fit(Xtr, Ytr)
    P_forest = forest.predict(Xte)

    def score(P):
        err = np.abs(P - Yte) / span
        return -float(err.mean())

    return {
        "guesser_ours": score(P_ours),
        "guesser_forest": score(P_forest),
    }


def race(train_csv, test_csv) -> dict[str, float]:
    """Score our tuner and guesser against standard rivals on test_csv.

    Returns {method: score}, higher is better. Tuner keys: "ours",
    "random_search", "forest_tuner" (mean normalised goal value of the build
    each returns). Guesser keys: "guesser_ours", "guesser_forest" (negative
    mean range-scaled absolute error of predicted goals).
    """
    results = _race_tuners(test_csv)
    results.update(_race_guessers(train_csv, test_csv))
    return results

