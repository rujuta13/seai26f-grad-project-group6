"""step24.py: flow-mode welcome-offer shortlist and sign-up drift warning.

The client's two requests map onto the flow-mode functions already built for
arriving rows:
  - Welcome offers: stream keeps each new customer who is not dominated by the
    training customers or by earlier arrivals, so the kept rows are the ones
    worth a welcome offer.
  - Drift warning: drift flags the first new sign-up at which the running count
    of rows outside their step2 80% interval is significantly above the
    training miss rate.

Both behaviours are implemented in step14 (which itself reuses step4), so this
module reuses them unchanged and only fixes the public signatures.
"""
import step14


def stream(train_csv, rows) -> list[bool]:
    """Keep (True) or not (False) each arriving row, in arrival order.

    Uses only train_csv and the rows that arrived before each row. A row is kept
    when no training row or earlier arrived row dominates it (at least as good on
    every goal and strictly better on one).
    """
    return step14.stream(train_csv, rows)


def drift(train_csv, rows) -> int | None:
    """Index into `rows` of the first row at which new rows stop looking like train_csv.

    Returns None if no drift is detected.
    """
    return step14.drift(train_csv, rows)

