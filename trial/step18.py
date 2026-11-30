"""step18.py: fix a bad build by changing as few flags as possible.

The client's two requests both map onto this function. "What would he need to
improve to make our shortlist?" and "What training focus would turn our weak
penalty-taker into a reliable one?" are answered by the same search: find the
good training row that differs from the bad row in the fewest input columns,
keeping any frozen columns unchanged. The search itself is step8's fix,
reused unchanged.
"""
import step8


def fix(train_csv, row, frozen=()) -> dict:
    """Return the row's inputs with as few values changed as possible so it becomes good.

    `row` is a bad row with its goal columns removed. Columns named in `frozen`
    are never changed. Raises ValueError if no good training row agrees with
    the row on all frozen columns.
    """
    return step8.fix(train_csv, row, frozen=frozen)

