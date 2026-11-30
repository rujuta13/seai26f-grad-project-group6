"""step25.py: blame the input columns behind the bad rows.

The client's two questions, why some customers never respond to campaigns and
what the complaining customers have in common, both come down to the same
ranking of input columns by how strongly they associate with bad rows. step15
already exposes that ranking (built on step5), so this module reuses it
unchanged and only fixes the public signature.
"""
from step15 import blame as _step15_blame


def blame(train_csv) -> list[str]:
    """Input column names, most to blame for bad rows (bad on the goals) first."""
    return _step15_blame(train_csv)

