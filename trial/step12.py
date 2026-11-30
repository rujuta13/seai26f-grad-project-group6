"""step12.py: guess a player's goals (penalties, strength, and the rest) from flags.

The client's questions are answered by step2's neighbour model, which already
estimates every goal with an 80% range calibrated on the training data. This
module reuses that model unchanged and only fixes the public signature.
"""
import step2


def guess(train_csv, row) -> dict[str, tuple[float, float, float]]:
    """Estimate every goal for a player given by its flags.

    `row` has its goal columns removed. Returns {goal: (estimate, low, high)}
    where low..high is the range the true value is fairly sure to fall in.
    """
    return step2.guess(train_csv, row)

