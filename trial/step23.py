"""step23.py: certify whether two groups of customer measurements really differ.

Answers the client's two questions: whether the last campaign really lifted
purchases, and whether families with teenagers really shop differently. Both
reduce to comparing two samples of purchase counts or amounts. The test is
step3's two-sided permutation test on the difference of means, reused through
step13 unchanged. This module only fixes the public signature.
"""
from step13 import same as _step13_same


def same(xs, ys) -> bool:
    """Return True if the two samples are not really different (the gap is noise).

    xs, ys: lists of numbers (e.g. run times). Returns False only when the
    difference in means is statistically significant at the 5% level.
    If either sample is empty there is nothing to show a difference, so True.
    """
    return _step13_same(xs, ys)

