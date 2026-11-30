"""step13.py: certify whether two groups of measurements differ.

Client questions this serves:
- Is the shortlist really better than the league average, or is that luck?
- Are strikers better penalty takers than midfielders, or does it just look that way?

The check is the same one used for run times in step3: a seeded permutation
test on the Mann-Whitney U statistic, with Cliff's delta as the practical-size
check. A gap is reported as real only when it is both statistically
significant and non-negligible.
"""

import step3


def same(xs, ys) -> bool:
    """True if xs and ys are NOT really different (the gap is noise).

    xs, ys: lists of numbers (e.g. run times, or goal values for two groups of
    players). Non-finite values are ignored. Returns False only when the
    difference is both statistically significant (permutation test,
    alpha = 0.05) and non-negligible (|Cliff's delta| >= 0.147). Empty inputs
    cannot show a difference, so they return True.
    """
    return step3.same(xs, ys)

