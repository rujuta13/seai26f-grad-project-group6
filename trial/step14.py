"""step14.py: flow monitoring for the scouting client.

stream(): keep a scouting report only if no training build or earlier-streamed
report dominates it on the goals, so the kept rows are the ones worth following up.

drift(): warn at the first block of recent reports whose inputs or goals no
longer match the training file.

Both use the step4 logic, which only looks at train_csv and the rows already seen.
"""

import step4


def stream(train_csv, rows) -> list[bool]:
    """Return one keep (True) or drop (False) decision per row, in order.

    Each decision uses only train_csv and the rows before it in `rows`.
    A row is kept if no earlier-known build dominates it on every goal.
    Rows with a missing or non-numeric goal value are dropped.
    """
    return step4.stream(train_csv, list(rows))


def drift(train_csv, rows) -> int | None:
    """Return the index into `rows` where new rows first stop matching train_csv, or None.

    The check runs in blocks of recent rows. A block is flagged when most of its
    rows lie far from every training row, or when its goal values differ
    significantly from the training goal values.
    """
    return step4.drift(train_csv, list(rows))

