"""step22.py: guess how much a new customer buys online versus in store, and
whether they will answer the next campaign.

The client's two questions map onto goals already in the customer file:
NUMWEBPURCHASES+ and NUMSTOREPURCHASES+ for purchase channels, and RESPONSE+
for campaign response. step2's neighbour model already estimates every goal
with an 80% range calibrated on the training data, so this module reuses it
unchanged and only fixes the public signature.
"""
import step2


def guess(train_csv, row) -> dict[str, tuple[float, float, float]]:
    """Estimate every goal for a customer given by its flags.

    `row` has its goal columns removed. Returns {goal: (estimate, low, high)}
    where low..high is the range the true value is fairly sure to fall in.
    """
    return step2.guess(train_csv, row)

