"""step8.py: fix a bad build by changing as few flags as possible.

Method: a training row counts as good when no other training row dominates it
(the Pareto front, as in step1). The client's row has no goal values, so the
fix cannot be checked by predicting goals. Instead, the fix is an observed good
training row. Candidates must match the row on every frozen column. The chosen
candidate is the one whose inputs differ from the row in the fewest columns.
Ties go to the candidate with the best mean min-max-normalised goal value, as
in step1. Only the columns that differ are changed in the returned dict.
"""
import numpy as np

from step1 import _load, _input_matrix, _goal_matrix


def fix(train_csv, row, frozen=()) -> dict:
    """Return the row's inputs with as few values changed as possible so it becomes good.

    `row` is a bad row with its goal columns removed. Columns named in `frozen`
    are never changed. Raises ValueError if no good training row agrees with
    the row on all frozen columns.
    """
    rows, input_cols, max_cols, min_cols = _load(train_csv)
    if not rows:
        raise ValueError("train_csv has no rows to fix against")
    G = _goal_matrix(rows, max_cols, min_cols)
    if G.shape[1] == 0:
        raise ValueError("train_csv has no goal columns")

    frozen = set(frozen)
    n = G.shape[0]

    # Pareto front over the training rows (same dominance test as step1.best).
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        ge = np.all(G >= G[i], axis=1)
        gt = np.any(G > G[i], axis=1)
        dominated[i] = np.any(ge & gt)
    on_front = ~dominated

    X = _input_matrix(rows, input_cols)
    row_vec = np.array([float(row.get(c, 0.0)) for c in input_cols], dtype=float)

    # Candidates: good rows that agree with the client's row on every frozen column.
    ok = on_front.copy()
    frozen_idx = [j for j, c in enumerate(input_cols) if c in frozen]
    if frozen_idx:
        ok &= np.all(X[:, frozen_idx] == row_vec[frozen_idx], axis=1)
    candidates = np.flatnonzero(ok)
    if candidates.size == 0:
        raise ValueError(
            "no good training row agrees with the row on the frozen columns"
        )

    # Fewest changed inputs first.
    changed = np.sum(X != row_vec, axis=1)
    min_changed = changed[candidates].min()
    tied = candidates[changed[candidates] == min_changed]

    # Break ties by mean normalised goal value (larger is better).
    mn = G.min(axis=0)
    mx = G.max(axis=0)
    span = np.where(mx > mn, mx - mn, 1.0)
    score = ((G - mn) / span).mean(axis=1)
    pick = int(tied[int(np.argmax(score[tied]))])

    # Keep the original values where they are unchanged or frozen.
    result = {}
    for j, c in enumerate(input_cols):
        if c in frozen or X[pick, j] == row_vec[j]:
            result[c] = row.get(c, 0.0)
        else:
            result[c] = float(X[pick, j])
    return result

