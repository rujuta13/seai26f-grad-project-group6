"""step8.py: smallest set of flag changes that turns a slow build into a fast one.

The search works on the step2 forest models, so no candidate is benchmarked.
A flag set counts as good when its predicted goals beat the training median on
every goal. The search tries 1 changed flag, then 2, and so on up to
`_MAX_CHANGES`. At the first size that yields a good candidate it returns the
one with the smallest normalised predicted goal sum. Flags named in `frozen`
are never changed. If no candidate is good, it returns the candidate that beats
the median on the most goals, using the fewest changes to break ties.
"""

import csv
import itertools
import math

import numpy as np

import step1
import step2


_MAX_CHANGES = 4        # largest number of flags changed at once
_MAX_PER = 50_000       # largest candidate batch for one column combination
_MAX_TOTAL = 300_000    # cap on total candidates scored across the search


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _read_raw(train_csv):
    with open(train_csv, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [r for r in reader if any(c.strip() for c in r)]


def _predict_min(models, goal_names, signs, X):
    """Predicted goals in minimisation units, shape (rows, goals)."""
    cols = []
    for name, s in zip(goal_names, signs):
        info = models[name]
        if info["rf"] is None:
            cols.append(np.full(X.shape[0], s * info["median"], dtype=float))
            continue
        pred = info["rf"].predict(X)
        est = np.exp(pred) if info["log"] else pred
        cols.append(s * np.asarray(est, dtype=float))
    return np.column_stack(cols)


def _apply(row, inputs, options, changes):
    out = dict(row)
    for c, i in changes:
        out[inputs[c][0]] = options[c][int(i)][1]
    return out


def fix(train_csv, row, frozen=()) -> dict:
    """Return the row's inputs with as few values changed as possible so it becomes good.

    `frozen` names input columns that must not change. The result is a copy of
    `row` with only the changed values replaced.
    """
    if isinstance(frozen, str):
        frozen = (frozen,)
    frozen_set = set(frozen)

    inputs, encoders, models = step2._fit(train_csv)
    _, _, goal_names, G, n = step1._load(train_csv)
    if n == 0 or not goal_names:
        return dict(row)

    signs = np.array([-1.0 if g.endswith("+") else 1.0 for g in goal_names], dtype=float)
    med = np.median(G, axis=0)  # sign-adjusted, so smaller is better
    scale = np.where(np.abs(med) > 0, np.abs(med), 1.0)
    n_goals = len(goal_names)

    x0 = step2._encode_row(row, inputs, encoders)

    def evaluate(X):
        P = _predict_min(models, goal_names, signs, X)
        better = (P < med).sum(axis=1)
        score = (P / scale).sum(axis=1)
        return better, score

    # The row may already be good as it stands.
    b0, _ = evaluate(x0.reshape(1, -1))
    if int(b0[0]) == n_goals:
        return dict(row)

    # Candidate values per input column, as (encoded code, output value).
    raw = _read_raw(train_csv)
    options = []
    for c, ((name, j), codes) in enumerate(zip(inputs, encoders)):
        if name in frozen_set:
            options.append([])
            continue
        if codes is None:
            vals = set()
            for r in raw:
                v = _num(r[j]) if j < len(r) else math.nan
                if math.isfinite(v):
                    vals.add(v)
            opts = [(v, v) for v in sorted(vals) if v != x0[c]]
        else:
            opts = [(float(code), text) for text, code in codes.items()
                    if float(code) != x0[c]]
        options.append(opts)

    codes_arr = [np.array([o[0] for o in opts], dtype=float) for opts in options]
    eligible = [c for c in range(len(inputs)) if options[c]]
    max_k = min(_MAX_CHANGES, len(eligible))

    best_fb = None  # (key, cols, idx_row)
    evaluated = 0
    exhausted = False

    for k in range(1, max_k + 1):
        best_good = None  # (score, cols, idx_row)
        for cols in itertools.combinations(eligible, k):
            size = math.prod(len(options[c]) for c in cols)
            if size == 0 or size > _MAX_PER:
                continue
            if evaluated + size > _MAX_TOTAL:
                exhausted = True
                break

            idx = np.array(
                list(itertools.product(*(range(len(options[c])) for c in cols))),
                dtype=int,
            )
            X = np.repeat(x0[None, :], idx.shape[0], axis=0)
            for t, c in enumerate(cols):
                X[:, c] = codes_arr[c][idx[:, t]]
            evaluated += idx.shape[0]

            b, score = evaluate(X)

            good = b == n_goals
            if good.any():
                r = int(np.argmin(np.where(good, score, np.inf)))
                if best_good is None or score[r] < best_good[0]:
                    best_good = (float(score[r]), cols, idx[r])

            # Fallback ranking: most goals beaten, then fewest changes, then score.
            order = np.lexsort((score, -b))
            r = int(order[0])
            key = (-int(b[r]), k, float(score[r]))
            if best_fb is None or key < best_fb[0]:
                best_fb = (key, cols, idx[r])

        if best_good is not None:
            _, cols, idx_row = best_good
            return _apply(row, inputs, options, list(zip(cols, idx_row)))
        if exhausted:
            break

    if best_fb is None:
        return dict(row)
    _, cols, idx_row = best_fb
    return _apply(row, inputs, options, list(zip(cols, idx_row)))

