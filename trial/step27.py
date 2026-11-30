"""step27.py: pick the best customers to target while labelling at most `budget` rows.

The client's two questions are served by one call:

- "Find the best customers to target while test-mailing only 50 people":
      choose(blind, label, budget=50)
- "If I care most about store visits rather than web orders, who should I target instead?":
      choose(blind, label, budget=50, goal="NUMSTOREPURCHASES+")

Row indices returned, and passed to `label`, refer to the rows of `blind_csv` as given.
"""

import step7


def choose(blind_csv, label, budget=30, goal=None) -> int:
    """Return the index of the best row found, calling label() at most `budget` times.

    blind_csv: MOOT-format csv whose goal cells are all '?'.
    label(i): returns the goal values of row i as a dict {goal column: value}.
              It may be called at most `budget` times; a further call raises RuntimeError.
    budget: maximum number of label() calls. Must be at least 1.
    goal: optional single goal column name (e.g. "NUMSTOREPURCHASES+" or
          "NUMWEBPURCHASES") to optimise alone. If None, all goals are optimised together.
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

    return int(step7.choose(blind_csv, counted_label, budget=budget, goal=goal))

