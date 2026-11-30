"""step26.py: justify the campaign group and single-customer ratings for the sales director.

The client asks:
- "Explain to the sales director why this group should get the next campaign."
- "Why did you mark this customer as low value? Give me reasons I can act on."

explain() gives plain-language reasons, each a count or median from the training
file, for what makes customers good. why() rates one customer (goals included
when present, otherwise a model estimate) and adds checkable input attributes.
Both delegate to step16, which holds the shared logic.
"""

import step16


def explain(train_csv) -> str:
    """Reasons, in plain words a skeptical expert can check, for what makes rows good.

    Every reason is a count or median taken from the training file. These are
    associations in the sample, not proven causes.
    """
    return step16.explain(train_csv)


def why(train_csv, row) -> str:
    """One or two sentences on why this row (goals included) is good or bad.

    If the row carries its goal values, the rating is exact and is checked
    against the training rows. Otherwise the rating is a model estimate and
    the sentence says so. `row` itself is not modified.
    """
    return step16.why(train_csv, dict(row))

