"""step20.py: race our shortlist and penalty guesser against simple rivals on test_csv.

Shortlist race: our method ranks the test rows by the goal values step2 predicts
from their flags, then keeps the top 5%. The rival is the simple "top overall
rating" list, which keeps the rows with the highest OVR. Each shortlist is scored
by the mean min-max-normalised true goal value of its members (higher is better).

Penalty race: our step2 neighbour estimate of Penalties+ against an off-the-shelf
random-forest regressor on the same flags. Scored as the negative mean absolute
error, scaled by the penalty range on the test set (higher is better).
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

import step2
from step1 import _load, _input_matrix, _goal_matrix

_SHORTLIST_FRACTION = 0.05
_OVR = "OVR"
_PENALTY = "Penalties+"
_SEED = 0
_FOREST_TREES = 200


def _shortlist_size(n):
    return max(1, int(np.floor(_SHORTLIST_FRACTION * n)))


def _race_shortlists(train_csv, test_rows, test_max, test_min):
    n = len(test_rows)
    goals = list(test_max) + list(test_min)
    k = min(_shortlist_size(n), n)

    # True goals, larger is better (min goals negated), and their normalisation.
    G = _goal_matrix(test_rows, test_max, test_min)
    mn = G.min(axis=0)
    mx = G.max(axis=0)
    span = np.where(mx > mn, mx - mn, 1.0)

    def normalised(M):
        return ((M - mn) / span).mean(axis=1)

    true_score = normalised(G)

    # Sign vector so predicted raw goals are on the same larger-is-better scale.
    sign = np.array([1.0] * len(test_max) + [-1.0] * len(test_min), dtype=float)

    # Our shortlist: rank test rows by step2's predicted goals.
    P = np.array(
        [[step2.guess(train_csv, r)[g][0] for g in goals] for r in test_rows],
        dtype=float,
    )
    pred_score = normalised(P * sign)
    ours_pick = np.argsort(-pred_score, kind="stable")[:k]

    # Rival: the top k rows by overall rating.
    ovr = np.array([float(r.get(_OVR, 0.0)) for r in test_rows], dtype=float)
    ovr_pick = np.argsort(-ovr, kind="stable")[:k]

    return {
        "ours": float(true_score[ours_pick].mean()),
        "top_ovr": float(true_score[ovr_pick].mean()),
    }


def _race_penalty_guessers(train_csv, test_rows, test_max, test_min):
    goals = list(test_max) + list(test_min)
    if _PENALTY not in goals:
        raise ValueError(f"test_csv has no {_PENALTY!r} goal column")

    train_rows, train_inputs, _, _ = _load(train_csv)
    y_true = np.array([float(r[_PENALTY]) for r in test_rows], dtype=float)
    span = float(y_true.max() - y_true.min())
    span = span if span > 0 else 1.0

    # Our guesser: step2 neighbour estimate of Penalties+ from each test row's flags.
    pred_ours = np.array(
        [step2.guess(train_csv, r)[_PENALTY][0] for r in test_rows], dtype=float
    )

    # Off-the-shelf rival: random forest on the same flags.
    Xtr = _input_matrix(train_rows, train_inputs)
    Xte = _input_matrix(test_rows, train_inputs)
    ytr = np.array([float(r[_PENALTY]) for r in train_rows], dtype=float)
    if Xtr.shape[1] == 0:
        Xtr = np.zeros((len(train_rows), 1), dtype=float)
        Xte = np.zeros((len(test_rows), 1), dtype=float)
    forest = RandomForestRegressor(n_estimators=_FOREST_TREES, random_state=_SEED)
    forest.fit(Xtr, ytr)
    pred_forest = forest.predict(Xte)

    def score(pred):
        return -float(np.abs(pred - y_true).mean()) / span

    return {
        "guesser_ours": score(pred_ours),
        "guesser_forest": score(pred_forest),
    }


def race(train_csv, test_csv) -> dict[str, float]:
    """Race our shortlist and penalty guesser against simple rivals on test_csv.

    Returns {method: score}, higher is better, always including "ours".
    Shortlist keys: "ours" (our predicted shortlist), "top_ovr" (the top
    overall-rating list). Both score the mean min-max-normalised true goal value
    of the shortlisted rows. Guesser keys: "guesser_ours" (step2 estimate of
    Penalties+) and "guesser_forest" (random forest), scored as the negative
    range-scaled mean absolute error.
    """
    test_rows, _, test_max, test_min = _load(test_csv)
    if not test_rows:
        return {"ours": 0.0, "top_ovr": 0.0, "guesser_ours": 0.0, "guesser_forest": 0.0}

    results = _race_shortlists(train_csv, test_rows, test_max, test_min)
    results.update(_race_penalty_guessers(train_csv, test_rows, test_max, test_min))
    return results

