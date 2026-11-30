"""step5.py: blame the input columns behind the bad rows.

Method: rank every row by its mean min-max-normalised goal value (the same
measure step1 uses, larger is better). The bottom quarter of rows are the bad
rows. Each input column is then scored by how much its mean in the bad rows
exceeds its mean over all rows, in units of the column's overall standard
deviation. Columns that are switched on far more often in bad rows come first.
"""
import math

import numpy as np

from step1 import _load, _input_matrix, _goal_matrix

_BAD_FRACTION = 0.25  # share of rows (worst by goal score) treated as bad


def blame(train_csv) -> list[str]:
    """Input column names, most to blame for bad rows (bad on the goals) first."""
    rows, input_cols, max_cols, min_cols = _load(train_csv)
    n = len(rows)
    if n == 0 or not input_cols:
        return list(input_cols)

    G = _goal_matrix(rows, max_cols, min_cols)
    if G.shape[1] == 0:
        # No goals, so nothing is bad: keep the file's column order.
        return list(input_cols)

    mn = G.min(axis=0)
    mx = G.max(axis=0)
    span = np.where(mx > mn, mx - mn, 1.0)
    score = ((G - mn) / span).mean(axis=1)

    n_bad = max(1, int(math.floor(_BAD_FRACTION * n)))
    bad = np.argsort(score, kind="stable")[:n_bad]

    X = _input_matrix(rows, input_cols)
    mean_all = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    effect = (X[bad].mean(axis=0) - mean_all) / sd

    order = np.argsort(-effect, kind="stable")
    return [input_cols[int(i)] for i in order]

