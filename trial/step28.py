"""step28.py: nudge a drifting customer back, or find the offer that turns a
deal-only shopper into a regular one.

Both of the client's questions are the same search: find the good training
customer that differs from the bad row in the fewest input columns, keeping
any frozen columns unchanged. The smallest nudge is the fewest changed inputs,
and the offer is the changed inputs that make the shopper look like a regular.
The search itself is step8's fix, reused unchanged.
"""
import step8


def fix(train_csv, row, frozen=()) -> dict:
    """Return the row's inputs with as few values changed as possible so it becomes good.

    `row` is a bad row with its goal columns removed. Columns named in `frozen`
    are never changed. Raises ValueError if no good training row agrees with
    the row on all frozen columns.
    """
    return step8.fix(train_csv, row, frozen=frozen)

