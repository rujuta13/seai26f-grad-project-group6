"""step15.py: blame analysis for the two scouting questions.

The client asks which inputs go with weak penalties ("weak from the spot")
and which inputs go with physical strength. Each goal is therefore scored
on its own: a row is bad on a goal when it sits in the worst quartile of
that goal (after sign-adjusting so that smaller is worse). For each input
column, the blame on one goal is the expected absolute shift in the bad-row
rate across that column's values, as in step5. A column's total blame is
the sum of its shifts over all goals, so a column that explains weak
penalties or weak strength (or both) ranks high. Ties keep file order.
"""

import numpy as np

import step1


_BAD_QUANTILE = 0.75  # rows at or above this badness on a goal count as "bad"


def _shift(col, bad, p_bad):
    """Expected absolute shift in the bad-row rate across the values of one column."""
    s = 0.0
    for v in np.unique(col):
        m = col == v
        s += float(m.mean()) * abs(float(bad[m].mean()) - p_bad)
    return s


def blame(train_csv) -> list[str]:
    """Input column names, most to blame for bad rows (bad on the goals) first.

    Blame is accumulated over goals. For each goal, rows are min-max scaled
    so that 1 is the worst observed value (goals are already sign-adjusted so
    smaller is better). The top quartile on that goal is "bad", and each input
    column gains the expected absolute shift in the bad-row rate across its
    values. Goals with no spread contribute nothing. Columns with larger
    total shifts come first. Ties keep file order.
    """
    names, X, _, G, n = step1._load(train_csv)
    k = len(names)
    if n == 0 or k == 0:
        return list(names)
    if G.shape[1] == 0:
        # No goals means no notion of bad rows: nothing to blame.
        return list(names)

    total = np.zeros(k, dtype=float)
    for g in range(G.shape[1]):
        col_g = G[:, g]
        lo = float(col_g.min())
        hi = float(col_g.max())
        if hi - lo <= 0:
            continue  # constant goal: no bad rows on this goal
        badness = (col_g - lo) / (hi - lo)
        cut = float(np.quantile(badness, _BAD_QUANTILE))
        bad = badness >= cut
        if not bad.any() or bad.all():
            continue
        p_bad = float(bad.mean())
        for c in range(k):
            total[c] += _shift(X[:, c], bad, p_bad)

    order = sorted(range(k), key=lambda c: (-total[c], c))
    return [names[c] for c in order]

