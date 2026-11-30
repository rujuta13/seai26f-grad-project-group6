"""step15.py: blame the input columns behind the bad rows.

The client's two questions, why some players are weak from the spot and what
separates the physically strong players, both come down to the same ranking of
input columns by how strongly they associate with bad rows. step5 already
computes that ranking over all goal columns, so this module reuses it unchanged
and only fixes the public signature.
"""
from step5 import blame as _step5_blame


def blame(train_csv) -> list[str]:
    """Input column names, most to blame for bad rows (bad on the goals) first."""
    return _step5_blame(train_csv)

