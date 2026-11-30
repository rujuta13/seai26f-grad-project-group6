"""step25.py: blame analysis for the two retail client questions.

The client asks:
- "Why do some customers never respond to campaigns?"
- "What do the customers who complain have in common?"

Both questions are about the goals RESPONSE+ and COMPLAIN-, which step1
already sign-adjusts so that smaller is worse. blame() reuses step15.blame,
which scores each goal on its own and adds up the per-goal blame for each
input column. Columns that go with non-responders or complainers therefore
rank high.
"""

import step15


def blame(train_csv) -> list[str]:
    """Input column names, most to blame for bad rows (bad on the goals) first.

    A row is bad on a goal when it sits in the worst quartile of that goal.
    Ties keep file order.
    """
    return step15.blame(train_csv)

