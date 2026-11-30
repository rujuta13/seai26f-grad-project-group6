"""step17.py: pick the best build while benchmarking at most `budget` rows.

The client's two requests map onto this function as follows:
  - Best strong penalty-taker with 20 scouting visits: budget=20, with goal set
    to the penalty column (e.g. "Penalties+") when only penalties should count.
  - Best player under 24 in a league already scouted: the caller passes a
    blind_csv already filtered to those players, since this function takes no
    filter argument.

The search itself is step7's budget-limited search, reused unchanged.
"""
import step7


def choose(blind_csv, label, budget=30, goal=None) -> int:
    """Return the index of the best row found, benchmarking at most `budget` rows.

    blind_csv: MOOT csv whose goal cells are all '?'.
    label(i): returns the goals of row i as {goal column: value}. Called at most
              `budget` times.
    goal: optional goal column name; if given, only that goal is optimised.
    """
    return step7.choose(blind_csv, label, budget=budget, goal=goal)

