"""step3.py: certify whether two sets of measurements differ.

A difference is reported only when it is both statistically significant and
large enough to matter. Significance comes from a seeded permutation test on
the Mann-Whitney U statistic (no distributional assumptions, so it suits
noisy run times). Practical size comes from Cliff's delta, a non-parametric
effect size, compared against the "negligible" cutoff of Romano et al. (2006).
"""

import numpy as np


_SEED = 1
_PERMS = 2000
_ALPHA = 0.05
_MIN_EFFECT = 0.147  # |Cliff's delta| below this is negligible


def _clean(values):
    arr = np.asarray(list(values), dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _average_ranks(z):
    """Ranks of z (1-based), with tied values sharing their average rank."""
    _, inverse, counts = np.unique(z, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    avg = cum - (counts - 1) / 2.0
    return avg[inverse]


def _cliff_delta(ranks, n, m):
    """Cliff's delta of the first n ranked values (xs) against the last m (ys)."""
    u = ranks[:n].sum() - n * (n + 1) / 2.0  # Mann-Whitney U for xs
    return 2.0 * u / (n * m) - 1.0


def same(xs, ys) -> bool:
    """True if xs and ys are NOT really different (the gap is noise).

    xs, ys: lists of numbers (e.g. run times). Non-finite values are ignored.
    Returns False only when the difference is both statistically significant
    (permutation test, alpha = 0.05) and non-negligible (|Cliff's delta| >= 0.147).
    Empty inputs cannot show a difference, so they return True.
    """
    x = _clean(xs)
    y = _clean(ys)
    n, m = x.size, y.size
    if n == 0 or m == 0:
        return True

    z = np.concatenate([x, y])
    ranks = _average_ranks(z)
    observed = abs(_cliff_delta(ranks, n, m))
    if observed < _MIN_EFFECT:
        return True

    # Permutation test: shuffling the pooled ranks is equivalent to shuffling
    # the group labels, and keeps the test distribution-free.
    rng = np.random.default_rng(_SEED)
    at_least = 0
    for _ in range(_PERMS):
        shuffled = rng.permutation(ranks)
        if abs(_cliff_delta(shuffled, n, m)) >= observed - 1e-12:
            at_least += 1
    p_value = (at_least + 1) / (_PERMS + 1)

    return p_value >= _ALPHA

