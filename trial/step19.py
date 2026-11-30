"""step19.py: spot suspicious player records for the scouting client.

The client asks:
- "Flag player records that look like data-entry mistakes."
- "Which players are so unusual we should look twice before trusting their ratings?"

odd() delegates to step9.odd, which scores each row by how far its flags sit
from every training row and how far its goal values sit from the training
median. Higher scores mean the record is more likely a glitch or simply unlike
anything in the training file. The scores rank rows; they do not prove a
record is wrong.
"""

import step9


def odd(train_csv, rows) -> list[float]:
    """One suspicion score per row in `rows` (goals included); higher is odder.

    Each score combines input novelty (distance from the row's flags to the
    nearest training row, scaled by typical training spacing) with goal
    outlierness (the worst robust z-score over all goals, divided by 3).
    """
    return step9.odd(train_csv, list(rows))

