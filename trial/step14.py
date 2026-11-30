"""step14.py: flow-mode keep/discard decisions and drift warning for arriving scouting reports.

stream: each arriving row is kept when no training row or earlier arrived row
dominates it on the goals (the Pareto test from step1), so the kept rows are
the ones worth following up.

drift: each arriving row is checked against the 80% interval step2 predicts
from its flags. The first row where the running miss count is significantly
above the training miss rate triggers the warning, using the binomial test
from step4.

Both behaviours are already implemented in step4, so this module reuses that
code and only fixes the signatures the client asked for.
"""
import step4


def stream(train_csv, rows) -> list[bool]:
    """Keep (True) or discard (False) each arriving row, in arrival order.

    Uses only train_csv and the rows that arrived before each row. A row is
    kept when no training row or earlier arrived row dominates it (at least as
    good on every goal and strictly better on one).
    """
    return step4.stream(train_csv, list(rows))


def drift(train_csv, rows) -> int | None:
    """Index into `rows` of the first row at which new rows stop looking like train_csv.

    Returns None if no drift is detected.
    """
    return step4.drift(train_csv, list(rows))

