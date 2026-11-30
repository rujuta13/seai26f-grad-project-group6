"""step3.py: certify whether two sets of measurements really differ.

Method: two-sided permutation test on the difference of means. The observed gap
is compared with the gaps produced by randomly re-splitting the pooled values.
The p-value is the share of re-splits at least as extreme as the observed gap.
A fixed seed keeps the answer reproducible for the same inputs.
"""
import numpy as np

_ALPHA = 0.05        # significance level: a gap this unlikely by chance is "real"
_RESAMPLES = 10000   # number of random re-splits
_SEED = 0


def same(xs, ys) -> bool:
    """Return True if the two samples are not really different (the gap is noise).

    xs, ys: lists of numbers (e.g. run times). Returns False only when the
    difference in means is statistically significant at the 5% level.
    If either sample is empty there is nothing to show a difference, so True.
    """
    x = np.asarray(list(xs), dtype=float).ravel()
    y = np.asarray(list(ys), dtype=float).ravel()
    if x.size == 0 or y.size == 0:
        return True

    observed = abs(float(x.mean()) - float(y.mean()))
    if observed == 0.0:
        return True

    pooled = np.concatenate([x, y])
    n = x.size
    rng = np.random.default_rng(_SEED)

    count = 0
    for _ in range(_RESAMPLES):
        perm = rng.permutation(pooled)
        gap = abs(float(perm[:n].mean()) - float(perm[n:].mean()))
        if gap >= observed - 1e-12:
            count += 1

    p_value = (count + 1) / (_RESAMPLES + 1)
    return bool(p_value >= _ALPHA)

