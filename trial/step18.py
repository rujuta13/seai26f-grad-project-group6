"""step18.py: fix a bad build with as few flag changes as possible.

The client asks:
- "This player is close: what would he need to improve to make our shortlist?"
- "What training focus would turn our weak penalty-taker into a reliable one?"

fix() delegates to step8.fix, which searches the step2 forest models for the
smallest set of input changes (1 flag, then 2, and so on up to four) that
makes the build beat the training median on every goal. No candidate is
benchmarked. Flags named in `frozen` are never changed, so a scout can hold
fixed attributes that cannot be trained, such as height or preferred foot.
"""

import step8


def fix(train_csv, row, frozen=()) -> dict:
    """Return the row's inputs with as few values changed as possible so it becomes good.

    `row` is a bad row with its goal columns removed. Columns named in `frozen`
    must not change. The result is a copy of `row` in which only the changed
    values are replaced. `row` itself is not modified.
    """
    if isinstance(frozen, str):
        frozen = (frozen,)
    frozen = tuple(str(name) for name in frozen)
    return step8.fix(train_csv, dict(row), frozen=frozen)

