"""step19.py: flag player records that look like data-entry mistakes or unusual ratings.

The client's two questions both map onto step9's suspicion score: each row gets
a higher score the more it looks like a glitch or typo (unreadable or missing
cells, goal values far from what its flags predict) or unlike anything in
train_csv (unfamiliar flag sets). step9 already computes this, so this module
reuses it unchanged and only fixes the public signature.
"""
import step9


def odd(train_csv, rows) -> list[float]:
    """One suspicion score per row in `rows` (goals included); higher means more likely
    a glitch, a typo, or unlike anything in train_csv."""
    return step9.odd(train_csv, rows)

