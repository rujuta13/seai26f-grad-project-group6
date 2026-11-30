"""step29.py: spot customer records that look wrong or behave unlike anyone else.

The client asks:
- "Flag customer records that look wrong: impossible ages, odd incomes, typos."
- "Which customers behave unlike anyone else? Are they fraud, or just unusual?"

odd() delegates to step9.odd, which scores each row by how far its flags sit
from every training row and how far its goal values sit from the training
median. Higher scores mean the record is more likely a glitch, a typo, or
simply unlike anything in the training file. The scores rank records; they do
not prove that a record is wrong or fraudulent, so review flagged records
before acting on them.
"""

import step9


def odd(train_csv, rows) -> list[float]:
    """One suspicion score per row in `rows` (goals included); higher is odder.

    Each score combines input novelty (distance from the row's flags to the
    nearest training row, scaled by typical training spacing) with goal
    outlierness (the worst robust z-score over all goals, divided by 3).
    """
    return step9.odd(train_csv, list(rows))

