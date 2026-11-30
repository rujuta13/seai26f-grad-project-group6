"""step21.py: group customers into shopper kinds, and shortlist the best customers.

families reuses step1's flag clustering unchanged: k-means on the input
columns, with the cluster count (3..8) chosen by silhouette score. For about
2,200 rows the full silhouette search is cheap, so step1's version is used
as is.

best reuses step1's Pareto-front shortlist unchanged. Customers are strong
when no other customer is at least as good on every goal (channel purchases,
loyalty, no complaints) and strictly better on one, capped at 5% of rows.
"""
from step1 import families as _step1_families, best as _step1_best


def families(train_csv) -> list[int]:
    """One family (cluster) label per data row of train_csv, in file order."""
    return _step1_families(train_csv)


def best(train_csv) -> list[int]:
    """Row indices of the unusually good rows (best on all goals together), at most 5% of rows.

    Indices are returned best first.
    """
    return _step1_best(train_csv)

