"""step28.py: smallest nudge that brings a drifting customer back.

The client asks:
- "This customer is drifting away: what's the smallest nudge that brings them back?"
- "Which product offer would turn a deal-only shopper into a regular one?"

fix() delegates to step18.fix, which delegates to step8.fix. The search works on
the step2 forest models, so no candidate is benchmarked. Columns named in
`frozen` are never changed, so attributes the business cannot alter stay fixed.
"""

import step18


def fix(train_csv, row, frozen=()) -> dict:
    """Return the row's inputs with as few values changed as possible so it becomes good.

    `row` is a bad row with its goal columns removed. Columns named in `frozen`
    must not change. The result is a copy of `row` in which only the changed
    values are replaced. `row` itself is not modified.
    """
    return step18.fix(train_csv, dict(row), frozen=frozen)

