"""step26.py: justify the campaign group and single customer ratings in plain words.

The client's two requests, a case for the next campaign and a checkable reason
for rating a customer low, are both answered by step16, which in turn reuses
step6. explain gives the recommended group's reasons with the Pareto and
permutation-test checks, and why gives the verdict and the flagged columns for
one customer. This module reuses those functions unchanged and only fixes the
public signatures.
"""
import step16


def explain(train_csv) -> str:
    """Reasons, in plain words a skeptical expert can check, for what makes rows good."""
    return step16.explain(train_csv)


def why(train_csv, row) -> str:
    """One or two sentences on why this row (goals included) is good or bad."""
    return step16.why(train_csv, row)

