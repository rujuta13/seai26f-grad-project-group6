"""step22.py: guess web and store purchases, and campaign response, for a new customer.

The client asks:
- "Guess how much a new customer will buy online versus in store."
- "Guess whether this customer will answer our next campaign."

guess() delegates to step12.guess, which uses the step2 forest models. Each goal
gets a point estimate and a low..high range taken from out-of-bag residuals.
Goal columns in `row`, if any, are ignored.
"""

import step12


def guess(train_csv, row) -> dict[str, tuple[float, float, float]]:
    """Return {goal: (estimate, low, high)} for every goal of the training file.

    `row` is a dict of input column values with the goal columns removed.
    low..high is the range the true value is expected to fall in.
    """
    return step12.guess(train_csv, dict(row))

