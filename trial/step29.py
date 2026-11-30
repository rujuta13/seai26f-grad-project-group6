"""step29.py: flag customer records that look wrong, or behave unlike anyone else.

Step9's suspicion score already covers both client questions: unreadable or
missing cells, goal values far from what the flags predict, and flag sets unlike
anything in the training data. This module reuses it and adds one new check.
Step9 measures unfamiliarity with Euclidean distance over all inputs, so a single
extreme continuous input such as an impossible AGE or an odd INCOME can be
diluted. The extra term scores each continuous input column by its z-score
against the training data and adds only the part beyond a fixed limit.
"""
import numpy as np

import step9
from step1 import _load, _input_matrix
from step9 import _to_float

_Z_LIMIT = 4.0  # z-scores up to this are ordinary; only the excess is added


def odd(train_csv, rows) -> list[float]:
    """One suspicion score per row in `rows` (goals included); higher means more likely
    a glitch, a typo, or unlike anything in train_csv."""
    rows = list(rows)
    if not rows:
        return []

    base = step9.odd(train_csv, rows)

    train_rows, input_cols, _, _ = _load(train_csv)
    if not train_rows or not input_cols:
        return base

    X = _input_matrix(train_rows, input_cols)
    mean = X.mean(axis=0)
    sd = X.std(axis=0)
    # Binary flags are left to step9; only columns with several distinct values
    # (ages, incomes, counts, amounts) get the z-score check.
    continuous = [
        j for j in range(X.shape[1])
        if sd[j] > 0 and np.unique(X[:, j]).size > 2
    ]

    extra = np.zeros(len(rows), dtype=float)
    for i, r in enumerate(rows):
        worst = 0.0
        for j in continuous:
            v = _to_float(r.get(input_cols[j]))
            if v is None:
                continue  # unreadable cells are already penalised by step9
            worst = max(worst, abs(v - float(mean[j])) / float(sd[j]))
        extra[i] = max(0.0, worst - _Z_LIMIT)

    return [float(b) + float(e) for b, e in zip(base, extra)]

