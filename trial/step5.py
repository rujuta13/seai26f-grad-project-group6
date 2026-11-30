"""step5.py: blame analysis. Which input columns go with the bad rows?"""

import numpy as np

import step1


_BAD_QUANTILE = 0.75  # rows at or above this overall badness count as "bad"


def blame(train_csv) -> list[str]:
    """Input column names, most to blame for bad rows (bad on the goals) first.

    Each goal is min-max scaled so that 1 is the worst observed value
    (goals are already sign-adjusted so smaller is better). A row's badness
    is the sum of its scaled goals. The top quartile of rows by badness is
    "bad". For each input column, blame is the expected absolute shift in the
    bad-row rate across that column's values:

        sum over values v of P(v) * |P(bad | v) - P(bad)|

    Columns with larger shifts come first. Ties keep file order.
    """
    names, X, _, G, n = step1._load(train_csv)
    k = len(names)
    if n == 0 or k == 0:
        return list(names)
    if G.shape[1] == 0:
        # No goals means no notion of bad rows: nothing to blame.
        return list(names)

    lo = G.min(axis=0)
    hi = G.max(axis=0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    badness = ((G - lo) / rng).sum(axis=1)

    cut = np.quantile(badness, _BAD_QUANTILE)
    bad = badness >= cut
    if not bad.any() or bad.all():
        return list(names)

    p_bad = float(bad.mean())
    scores = []
    for c in range(k):
        col = X[:, c]
        s = 0.0
        for v in np.unique(col):
            m = col == v
            s += float(m.mean()) * abs(float(bad[m].mean()) - p_bad)
        scores.append(s)

    order = sorted(range(k), key=lambda c: (-scores[c], c))
    return [names[c] for c in order]

