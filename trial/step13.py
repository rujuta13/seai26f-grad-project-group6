"""step13.py: certify whether two groups of measurements really differ.

Answers the client's two questions: whether the shortlist really beats the
league average, and whether strikers really take better penalties than
midfielders. The test itself is step3's two-sided permutation test on the
difference of means, reused unchanged. This module fixes the public signature
and documents how the client's questions map onto it.
"""
from step3 import same as _permutation_same


def same(xs, ys) -> bool:
    """Return True if the two samples are not really different (the gap is noise).

    xs, ys: lists of numbers (e.g. run times). Returns False only when the
    difference in means is statistically significant at the 5% level.
    If either sample is empty there is nothing to show a difference, so True.
    """
    return _permutation_same(xs, ys)

