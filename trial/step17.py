"""step17.py: pick the best player for a scouting question while labelling at most `budget` rows.

The client's two questions are served by passing a blind file that already holds
only the eligible players, for example:

- "best strong penalty-taker, 20 scouts": choose(blind, label, budget=20, goal="Penalties")
- "best under 24 in a scouted league": the caller writes a blind file containing only
  rows with Age < 24 and League in the scouted leagues, then calls
  choose(filtered, label, budget=30)

Row indices returned and passed to `label` refer to the rows of `blind_csv` as given.
"""

import step7


def choose(blind_csv, label, budget=30, goal=None) -> int:
    """Return the index of the best row found, labelling at most `budget` rows.

    blind_csv: MOOT-format csv whose goal cells are all '?'.
    label(i): returns the goal values of row i as a dict {goal column: value}.
              It may be called at most `budget` times; a further call raises RuntimeError.
    budget: maximum number of label() calls. Must be at least 1.
    goal: optional single goal column name (e.g. "Penalties" or "Penalties+")
          to optimise alone. If None, all goals are optimised together.
    """
    if budget < 1:
        raise ValueError("budget must be at least 1")

    calls = 0

    def counted_label(i):
        nonlocal calls
        if calls >= budget:
            raise RuntimeError(f"label budget of {budget} exhausted")
        calls += 1
        return label(i)

    return step7.choose(blind_csv, counted_label, budget=budget, goal=goal)

