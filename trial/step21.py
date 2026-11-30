"""step21.py: customer families and best customers for the retail client.

families(): groups customers into shopper families by clustering their input
(flag) columns. Reuses step11.families, which picks k in 2..8 by silhouette
score and estimates the silhouette on a seeded sample when the file is large.

best(): the customers who are best on all goals together, Pareto-optimal over
every goal column and capped at 5% of rows. Reuses step1.best, which keeps the
most balanced members of the front when the front is larger than the cap.
"""

import step1
import step11


def families(train_csv) -> list[int]:
    """One family (cluster) label per data row of train_csv, in file order."""
    return step11.families(train_csv)


def best(train_csv) -> list[int]:
    """Row indices of the unusually good rows (best on all goals together).

    At most 5% of rows are returned, as sorted ints.
    """
    rows = step1.best(train_csv)
    return sorted(int(i) for i in rows)

