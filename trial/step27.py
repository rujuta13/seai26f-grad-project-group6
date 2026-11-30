"""step27.py: choose the best customers to target, with a limited test-mailing budget.

The client's two requests map onto this function as follows:
  - Best customers to target while test-mailing only 50 people: call with
    budget=50 and no goal, so every goal counts.
  - If store visits matter more than web orders: call with goal set to
    "NUMSTOREPURCHASES+" so only store purchases are optimised.

The budget-limited search is step17's choose, which delegates to step7's
search, reused unchanged. This module only fixes the public signature.
"""
import step17


def choose(blind_csv, label, budget=30, goal=None) -> int:
    """Return the index of the best row found, benchmarking at most `budget` rows.

    blind_csv: MOOT csv whose goal cells are all '?'.
    label(i): returns the goals of row i as {goal column: value}. Called at most
              `budget` times.
    goal: optional goal column name; if given, only that goal is optimised.
    """
    return step17.choose(blind_csv, label, budget=budget, goal=goal)

