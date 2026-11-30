"""step6.py: plain-language justification of the recommended flag set and of single builds.

Reuses step1 for loading, goal normalisation and the Pareto front, step3 for
the significance check, and step5 for the blame ordering.
"""
import numpy as np

from step1 import _load, _input_matrix, _goal_matrix, best
from step3 import same
import step5

_TOP_COLS = 3


def _norm_params(G):
    mn = G.min(axis=0)
    mx = G.max(axis=0)
    span = np.where(mx > mn, mx - mn, 1.0)
    return mn, span


def _goal_score(G, mn, span):
    return ((G - mn) / span).mean(axis=1)


def explain(train_csv) -> str:
    """Reasons, in plain words, for what makes rows good."""
    rows, input_cols, max_cols, min_cols = _load(train_csv)
    n = len(rows)
    if n == 0:
        return "No training rows, so no flag set can be recommended."
    goals = list(max_cols) + list(min_cols)
    if not goals:
        return "The file has no goal columns, so nothing can be rated good."

    G = _goal_matrix(rows, max_cols, min_cols)
    picks = best(train_csv)
    if not picks:
        return "No row is rated good, so no flag set is recommended."

    top = picks[0]
    top_row = rows[top]
    lines = []
    lines.append(
        f"Recommended row: training row {top} of {n}. It is on the Pareto front: "
        "no other training row is at least as good on every goal and strictly "
        "better on at least one."
    )
    lines.append(
        f"The front holds {len(picks)} kept rows (capped at 5% of rows), ranked by "
        "mean min-max-normalised goal value."
    )

    lines.append("Goal values for the recommended row, and how it compares:")
    for c in goals:
        vals = np.array([float(r[c]) for r in rows], dtype=float)
        v = float(top_row[c])
        if c.endswith("+"):
            share = float(np.mean(vals < v)) * 100.0
            lines.append(f"  {c} = {v:g}: higher than {share:.0f}% of training rows.")
        else:
            share = float(np.mean(vals > v)) * 100.0
            lines.append(f"  {c} = {v:g}: lower than {share:.0f}% of training rows.")

    X = _input_matrix(rows, input_cols)
    rate_top = X[picks].mean(axis=0)
    rate_all = X.mean(axis=0)
    diff = rate_top - rate_all
    order = np.argsort(-diff, kind="stable")
    lines.append(
        "Input columns switched on more often in the kept rows than overall "
        "(share on in kept rows vs all rows):"
    )
    shown = 0
    for i in order:
        if diff[i] <= 0 or shown >= _TOP_COLS:
            break
        lines.append(
            f"  {input_cols[int(i)]}: {rate_top[i] * 100:.0f}% vs {rate_all[i] * 100:.0f}%"
        )
        shown += 1
    if shown == 0:
        lines.append("  none; no input column is switched on more often in kept rows.")

    blame = step5.blame(train_csv)
    if blame:
        lines.append(
            "Columns the training data most associates with bad rows (avoid these): "
            + ", ".join(blame[:_TOP_COLS])
            + "."
        )

    picked_set = set(picks)
    rest = [i for i in range(n) if i not in picked_set]
    if rest:
        lines.append(
            "Check against the other rows (permutation test, 5% level, raw goal values):"
        )
        for c in goals:
            vals = [float(r[c]) for r in rows]
            kept_vals = [vals[i] for i in picks]
            rest_vals = [vals[i] for i in rest]
            if same(kept_vals, rest_vals):
                lines.append(f"  {c}: no significant difference from the other rows.")
            else:
                lines.append(f"  {c}: significantly different from the other rows.")

    return "\n".join(lines)


def why(train_csv, row) -> str:
    """One or two sentences on why this row (goals included) is good or bad."""
    rows, input_cols, max_cols, min_cols = _load(train_csv)
    if not rows:
        return "There are no training rows to compare against, so this build cannot be rated."
    if not (max_cols or min_cols):
        return "The file has no goal columns, so this build cannot be rated."

    G = _goal_matrix(rows, max_cols, min_cols)
    g = _goal_matrix([row], max_cols, min_cols)[0]

    ge = np.all(G >= g, axis=1)
    gt = np.any(G > g, axis=1)
    dominators = np.flatnonzero(ge & gt)

    mn, span = _norm_params(G)
    train_score = _goal_score(G, mn, span)
    row_score = float(((g - mn) / span).mean())
    pct = float(np.mean(train_score <= row_score)) * 100.0

    if dominators.size == 0:
        verdict = (
            "good, because no training row is at least as good on every goal and "
            "strictly better on one, so it is on the Pareto front"
        )
    else:
        verdict = (
            f"bad, because {dominators.size} training row(s) are at least as good on "
            f"every goal and strictly better on at least one (for example row "
            f"{int(dominators[0])})"
        )

    sentence = (
        f"This build is rated {verdict}; its average normalised goal value is "
        f"higher than {pct:.0f}% of training rows."
    )

    blamed_on = []
    for c in step5.blame(train_csv)[:_TOP_COLS]:
        try:
            if float(row.get(c, 0.0)) != 0.0:
                blamed_on.append(c)
        except (TypeError, ValueError):
            continue
    if blamed_on:
        sentence += (
            " It switches on " + ", ".join(blamed_on)
            + ", which the training data most associates with bad rows."
        )
    return sentence

