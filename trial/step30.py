"""step30.py: race our targeting and response guesser against simple rivals on test_csv.

The client asks:
- "Does our targeting beat simply mailing our highest-income customers?"
- "Does our response guesser beat an off-the-shelf model?"

Every score is lower-is-better. Goals are sign-adjusted so smaller is better,
then min-max scaled over the test rows, so a row's targeting score is the sum
of its scaled goals (0 is best on every goal).

Keys returned:
- "ours": step7.choose with the test rows as the blind pool and budget
  min(30, number of test rows). Score is the scaled goal sum of the chosen row.
- "top_income": mail the budget highest-INCOME customers and score the best of
  them by the same scaled goal sum.
- "random_search": the best row among a seeded random sample of the same size.
- "forest_tuner": a greedy scikit-learn random forest tuner with the same budget.
- "guesser": step2.guess point estimates for all goals. Score is the mean
  absolute error per goal divided by the training standard deviation, averaged.
- "forest_regressor": an off-the-shelf scikit-learn random forest trained on the
  same training rows, scored the same way as "guesser".
- "response_guesser": step2.guess point estimates for the RESPONSE goal alone.
  Score is the mean absolute error divided by the training standard deviation.
- "response_forest": an off-the-shelf random forest for the RESPONSE goal alone,
  scored the same way as "response_guesser".

Keys that cannot be computed (for example no INCOME column or no RESPONSE
column) are returned as NaN.
"""

import math
import os
import tempfile

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import step1
import step2
import step7
import step10


_BUDGET = 30
_SEED = 0
_FOREST_TREES = 100
_KEYS = [
    "ours",
    "top_income",
    "random_search",
    "forest_tuner",
    "guesser",
    "forest_regressor",
    "response_guesser",
    "response_forest",
]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _scaled_mae(pred, actual, sd):
    return float(np.mean(np.abs(pred - actual) / sd))


def race(train_csv, test_csv) -> dict[str, float]:
    """Compare our targeting and response guesser with simple rivals on test_csv.

    Returns {method: score} with lower scores better, including the key "ours".
    """
    nan_result = {key: math.nan for key in _KEYS}

    header, train_raw = step10._read(train_csv)
    _, test_raw = step10._read(test_csv)
    k = len(header)
    train_raw = [step10._pad(r, k) for r in train_raw]
    test_raw = [step10._pad(r, k) for r in test_raw]
    n_test = len(test_raw)

    goal_cols = [j for j, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    input_cols = [
        j for j, h in enumerate(header)
        if not (h.endswith("+") or h.endswith("-") or h.endswith("X"))
    ]
    input_names = [header[j] for j in input_cols]

    if n_test == 0 or not train_raw or not goal_cols:
        return nan_result

    goal_set = set(goal_cols)
    income_j = header.index("INCOME") if "INCOME" in header else None
    resp_cols = [j for j in goal_cols if header[j].startswith("RESPONSE")]
    resp_j = resp_cols[0] if resp_cols else None

    results = dict(nan_result)

    with tempfile.TemporaryDirectory() as tmp:
        # One combined file so training and test rows share the same input encoding.
        combined = os.path.join(tmp, "combined.csv")
        step10._write(combined, header, train_raw + test_raw)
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

        # Ours: step7 targeting on a blind copy of the test file.
        blind = os.path.join(tmp, "blind.csv")
        blind_rows = [
            ["?" if j in goal_set else c for j, c in enumerate(r)] for r in test_raw
        ]
        step10._write(blind, header, blind_rows)

        def label(i):
            return {header[j]: _num(test_raw[i][j]) for j in goal_cols}

        pick = step7.choose(blind, label, budget=budget)
        results["ours"] = float(S[pick])

        # Top-income rival: mail the budget highest-INCOME customers, score the best.
        if income_j is not None:
            income = np.array([_num(r[income_j]) for r in test_raw], dtype=float)
            key_vals = np.where(np.isfinite(income), -income, np.inf)
            order = sorted(range(n_test), key=lambda i: (key_vals[i], i))
            top_picks = np.array(order[:budget], dtype=int)
            results["top_income"] = float(S[top_picks].min())

        # Random search with the same budget.
        rs = np.random.default_rng(_SEED)
        rand_picks = rs.choice(n_test, size=budget, replace=False)
        results["random_search"] = float(S[rand_picks].min())

        # Off-the-shelf greedy forest tuner with the same budget.
        results["forest_tuner"] = step10._forest_search(X_te, S, budget)

        # Goal-wide prediction race: error scale from training goal spread.
        sd_goal = G_tr.std(axis=0)
        sd_goal = np.where(sd_goal > 0, sd_goal, 1.0)

        rf_all = RandomForestRegressor(
            n_estimators=_FOREST_TREES, random_state=_SEED, n_jobs=1
        )
        rf_all.fit(X_tr, G_tr)
        pred_rf = np.asarray(rf_all.predict(X_te), dtype=float).reshape(n_test, -1)
        results["forest_regressor"] = _scaled_mae(pred_rf, G_te, sd_goal)

        sign = np.array([-1.0 if g.endswith("+") else 1.0 for g in gnames])
        Pg = np.zeros((n_test, len(gnames)), dtype=float)
        for i, r in enumerate(test_raw):
            row = {name: r[j] for name, j in zip(input_names, input_cols)}
            est = step2.guess(train_csv, row)
            for c, g in enumerate(gnames):
                Pg[i, c] = sign[c] * est[g][0]
        results["guesser"] = _scaled_mae(Pg, G_te, sd_goal)

        # Response-only race: step2 guesser versus an off-the-shelf forest.
        if resp_j is not None:
            resp_name = header[resp_j]
            y_tr = np.array([_num(r[resp_j]) for r in train_raw], dtype=float)
            y_te = np.array([_num(r[resp_j]) for r in test_raw], dtype=float)
            tr_ok = np.isfinite(y_tr)
            te_ok = np.isfinite(y_te)
            if tr_ok.sum() >= 2 and te_ok.any():
                sd_resp = float(y_tr[tr_ok].std())
                sd_resp = sd_resp if sd_resp > 0 else 1.0

                errs = []
                for i in np.flatnonzero(te_ok):
                    row = {name: test_raw[i][j] for name, j in zip(input_names, input_cols)}
                    est = step2.guess(train_csv, row)
                    if resp_name in est:
                        errs.append(abs(est[resp_name][0] - y_te[i]) / sd_resp)
                if errs:
                    results["response_guesser"] = float(np.mean(errs))

                rf_resp = RandomForestRegressor(
                    n_estimators=_FOREST_TREES, random_state=_SEED, n_jobs=1
                )
                rf_resp.fit(X_tr[tr_ok], y_tr[tr_ok])
                pred_resp = np.asarray(rf_resp.predict(X_te[te_ok]), dtype=float)
                results["response_forest"] = float(
                    np.mean(np.abs(pred_resp - y_te[te_ok]) / sd_resp)
                )

    return {key: float(results[key]) for key in _KEYS}

