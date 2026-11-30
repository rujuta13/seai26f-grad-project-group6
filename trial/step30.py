"""step30.py: race our targeting and response guesser against simple rivals on test_csv.

Targeting race: mailing the same number of test customers (_MAILING_BUDGET).
Our method ranks the test customers by the goal values step2 predicts from
their flags and mails the top group. The rivals are the highest-INCOME
customers (the client's proposed alternative) and a uniform random group.
Each group is scored by the mean min-max-normalised true goal value of its
members (higher is better).

Response guesser race: our step2 neighbour estimate of RESPONSE+ against an
off-the-shelf random-forest regressor on the same flags. Scored as the
negative mean absolute error, scaled by the RESPONSE+ range on the test set
(higher is better).
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

import step2
from step1 import _load, _input_matrix, _goal_matrix
from step10 import _normalised_score

_MAILING_BUDGET = 50   # customers the campaign can mail
_INCOME = "INCOME"
_RESPONSE = "RESPONSE+"
_SEED = 0
_FOREST_TREES = 200


def _race_targeting(train_csv, test_rows, test_max, test_min):
    n = len(test_rows)
    goals = list(test_max) + list(test_min)
    k = min(_MAILING_BUDGET, n)

    if any(_INCOME not in r for r in test_rows[:1]):
        raise ValueError(f"test_csv has no {_INCOME!r} input column")

    # True goals, larger is better, normalised over the test set.
    G = _goal_matrix(test_rows, test_max, test_min)
    true_score = _normalised_score(G)

    # Our targeting: rank customers by step2's predicted goals.
    sign = np.array([1.0] * len(test_max) + [-1.0] * len(test_min), dtype=float)
    P = np.array(
        [[step2.guess(train_csv, r)[g][0] for g in goals] for r in test_rows],
        dtype=float,
    )
    pred_score = _normalised_score(P * sign)
    ours_pick = np.argsort(-pred_score, kind="stable")[:k]

    # Rival 1: mail the highest-income customers.
    income = np.array([float(r[_INCOME]) for r in test_rows], dtype=float)
    income_pick = np.argsort(-income, kind="stable")[:k]

    # Rival 2: mail a uniformly random group.
    rng = np.random.default_rng(_SEED)
    random_pick = rng.choice(n, size=k, replace=False)

    return {
        "ours": float(true_score[ours_pick].mean()),
        "top_income": float(true_score[income_pick].mean()),
        "random_targeting": float(true_score[random_pick].mean()),
    }


def _race_response_guessers(train_csv, test_rows, test_max, test_min):
    goals = list(test_max) + list(test_min)
    if _RESPONSE not in goals:
        raise ValueError(f"test_csv has no {_RESPONSE!r} goal column")

    train_rows, train_inputs, _, _ = _load(train_csv)
    y_true = np.array([float(r[_RESPONSE]) for r in test_rows], dtype=float)
    span = float(y_true.max() - y_true.min())
    span = span if span > 0 else 1.0

    # Our guesser: step2 neighbour estimate of RESPONSE+ from each test row's flags.
    pred_ours = np.array(
        [step2.guess(train_csv, r)[_RESPONSE][0] for r in test_rows], dtype=float
    )

    # Off-the-shelf rival: random forest on the same flags.
    Xtr = _input_matrix(train_rows, train_inputs)
    Xte = _input_matrix(test_rows, train_inputs)
    ytr = np.array([float(r[_RESPONSE]) for r in train_rows], dtype=float)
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
    """Race our targeting and response guesser against simple rivals on test_csv.

    Returns {method: score}, higher is better, always including "ours".
    Targeting keys: "ours" (our predicted mailing group), "top_income" (the
    highest-INCOME customers), "random_targeting" (a random group of the same
    size). Each scores the mean min-max-normalised true goal value of its group.
    Guesser keys: "guesser_ours" (step2 estimate of RESPONSE+) and
    "guesser_forest" (random forest), scored as the negative range-scaled
    mean absolute error.
    """
    test_rows, _, test_max, test_min = _load(test_csv)
    if not test_rows:
        return {
            "ours": 0.0,
            "top_income": 0.0,
            "random_targeting": 0.0,
            "guesser_ours": 0.0,
            "guesser_forest": 0.0,
        }

    results = _race_targeting(train_csv, test_rows, test_max, test_min)
    results.update(_race_response_guessers(train_csv, test_rows, test_max, test_min))
    return results

