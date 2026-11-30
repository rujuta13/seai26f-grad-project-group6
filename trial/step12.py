"""step12.py: guess each goal for a build before benchmarking it.

Penalties and strength (and every other goal) are estimated by the step2
forest models. The point estimate is the forest prediction. The low..high
range is the 5th to 95th percentile of out-of-bag residuals, so a wide range
means the forest has been less accurate on similar rows, and a narrow range
means it has been more accurate.
"""

import math

import step2


def guess(train_csv, row) -> dict[str, tuple[float, float, float]]:
    """Return {goal: (estimate, low, high)} for every goal of the training file.

    `row` is a dict of input column values with the goal columns removed.
    low..high is the range the true value is expected to fall in. Extra keys
    in `row` that are not input columns are ignored.
    """
    inputs_only = {k: v for k, v in dict(row).items() if not (
        k.endswith("+") or k.endswith("-")
    )}
    estimates = step2.guess(train_csv, inputs_only)

    result = {}
    for goal, (est, lo, hi) in estimates.items():
        e = float(est)
        low = float(lo)
        high = float(hi)
        if not math.isfinite(e):
            e = 0.0
        if not math.isfinite(low):
            low = e
        if not math.isfinite(high):
            high = e
        low, high = min(low, e), max(high, e)
        result[goal] = (e, low, high)
    return result

