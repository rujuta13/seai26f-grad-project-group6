"""step24.py: flow monitoring for new customer sign-ups.

stream(): keep a sign-up only if no training customer or earlier-streamed
sign-up dominates it on the goals, so the kept rows are the ones worth a
welcome offer.

drift(): warn at the first block of recent sign-ups whose inputs or goals no
longer match the training file.

Both delegate to step4, which only looks at train_csv and the rows already seen.
"""

import step4


def stream(train_csv, rows) -> list[bool]:
    """Return one keep (True) or drop (False) decision per row, in order.

    Each decision uses only train_csv and the rows before it in `rows`.
    A row is kept if no earlier-known customer dominates it on every goal.
    Rows with a missing or non-numeric goal value are dropped.
    """
    return step4.stream(train_csv, list(rows))


def drift(train_csv, rows) -> int | None:
    """Return the index into `rows` where new sign-ups first stop matching train_csv, or None.

    The check runs in blocks of recent rows. A block is flagged when most of its
    rows lie far from every training row, or when its goal values differ
    significantly from the training goal values.
    """
    return step4.drift(train_csv, list(rows))

