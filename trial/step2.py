"""step2.py: guess each goal's value for a flag set before benchmarking it.

Model: one random forest per goal, fitted on the training rows. The point
estimate is the forest prediction. The low/high range comes from the
out-of-bag residual quantiles (5th and 95th percentiles), so it reflects how
far the forest's predictions have actually missed on rows it did not train on.
Goals that are strictly positive are modelled on a log scale, which keeps
the estimates and ranges positive.
"""

import csv
import math

import numpy as np
from sklearn.ensemble import RandomForestRegressor


_CACHE = {}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _read_schema(header):
    inputs, goals = [], []
    for j, name in enumerate(header):
        if name.endswith("+") or name.endswith("-"):
            goals.append((name, j))
        elif name.endswith("X"):
            continue
        else:
            inputs.append((name, j))
    return inputs, goals


def _encode_train(raw, inputs):
    """Build the training input matrix and the per-column encoders."""
    n = len(raw)
    X = np.zeros((n, len(inputs)), dtype=float)
    encoders = []
    for c, (_, j) in enumerate(inputs):
        cells = [r[j] if j < len(r) else "" for r in raw]
        try:
            X[:, c] = [float(v) for v in cells]
            encoders.append(None)  # numeric column
        except ValueError:
            codes = {}
            for i, v in enumerate(cells):
                X[i, c] = codes.setdefault(v, len(codes))
            encoders.append(codes)  # categorical column
    return X, encoders


def _encode_row(row, inputs, encoders):
    """Encode one row dict with the same mapping used for training."""
    x = np.zeros(len(inputs), dtype=float)
    for c, ((name, _), codes) in enumerate(zip(inputs, encoders)):
        value = row.get(name)
        if codes is None:
            v = _num(value)
            x[c] = 0.0 if math.isnan(v) else v
        else:
            x[c] = codes.get("" if value is None else str(value), -1.0)
    return x


def _fit_goal(X, y):
    """Fit one goal. Returns a dict describing how to predict it."""
    ok = np.isfinite(y)
    Xk, yk = X[ok], y[ok]
    info = {
        "min": float(yk.min()) if yk.size else 0.0,
        "max": float(yk.max()) if yk.size else 0.0,
        "median": float(np.median(yk)) if yk.size else 0.0,
        "rf": None,
        "log": False,
        "res_lo": 0.0,
        "res_hi": 0.0,
    }
    if yk.size < 10:
        return info

    log = bool(np.all(yk > 0))
    target = np.log(yk) if log else yk

    rf = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        bootstrap=True,
        oob_score=True,
        random_state=0,
        n_jobs=1,
    )
    rf.fit(Xk, target)

    oob = rf.oob_prediction_
    good = np.isfinite(oob)
    if good.sum() >= 5:
        resid = target[good] - oob[good]
        info["res_lo"] = float(np.quantile(resid, 0.05))
        info["res_hi"] = float(np.quantile(resid, 0.95))
    info["rf"] = rf
    info["log"] = log
    return info


def _fit(train_csv):
    if train_csv in _CACHE:
        return _CACHE[train_csv]

    with open(train_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader if any(c.strip() for c in r)]

    inputs, goals = _read_schema(header)
    X, encoders = _encode_train(raw, inputs)

    models = {}
    for name, j in goals:
        y = np.array(
            [_num(r[j]) if j < len(r) else math.nan for r in raw], dtype=float
        )
        models[name] = _fit_goal(X, y)

    _CACHE[train_csv] = (inputs, encoders, models)
    return _CACHE[train_csv]


def guess(train_csv, row) -> dict[str, tuple[float, float, float]]:
    """Return {goal: (estimate, low, high)} for every goal of the training file.

    `row` is a dict of input column values with the goal columns removed.
    low..high is the range the true value is expected to fall in (the 5th to
    95th percentile of out-of-bag residuals, applied to the forest prediction).
    """
    inputs, encoders, models = _fit(train_csv)
    x = _encode_row(row, inputs, encoders).reshape(1, -1)

    result = {}
    for goal, info in models.items():
        if info["rf"] is None:
            # Too few rows to fit a model: fall back to the observed spread.
            result[goal] = (info["median"], info["min"], info["max"])
            continue

        pred = float(info["rf"].predict(x)[0])
        lo_t = pred + info["res_lo"]
        hi_t = pred + info["res_hi"]

        if info["log"]:
            est, low, high = math.exp(pred), math.exp(lo_t), math.exp(hi_t)
        else:
            est, low, high = pred, lo_t, hi_t

        low, high = min(low, est), max(high, est)
        result[goal] = (float(est), float(low), float(high))

    return result

