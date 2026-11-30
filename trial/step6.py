"""step6.py: plain-language justification for the recommended flag set and for single builds."""

import csv
import math

import numpy as np

import step1
import step2
import step5


_MIN_SUPPORT = 3  # a flag value must appear in this many builds to be discussed


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _raw(train_csv):
    with open(train_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader if any(c.strip() for c in r)]
    return header, raw


def _goal_names(header):
    return [h for h in header if h.endswith("+") or h.endswith("-")]


def explain(train_csv) -> str:
    """Plain-language reasons for what makes training builds good.

    Every claim is a count from the training file that a skeptical reader can
    recompute by hand. These are associations in the sample, not proven causes.
    """
    header, raw = _raw(train_csv)
    n = len(raw)
    if n == 0:
        return "No training builds were provided, so nothing can be explained."

    goals = _goal_names(header)
    good = step1.best(train_csv)
    if not good:
        return (
            f"None of the {n} training builds can be singled out: "
            "no build is Pareto-optimal on the goals "
            f"({', '.join(goals) if goals else 'no goal columns'})."
        )

    in_front = np.zeros(n, dtype=bool)
    in_front[good] = True
    base = in_front.mean()

    lines = [
        f"Goals: {', '.join(goals)}. A build is 'good' here if no other training build "
        "is at least as good on every goal and strictly better on at least one.",
        f"{len(good)} of {n} training builds ({base:.0%}) meet that test.",
        "The flags most associated with good builds, strongest first "
        "(each line gives the share of builds with that flag value that are good, "
        f"against the overall share of {base:.0%}):",
    ]

    shown = 0
    for name in step5.blame(train_csv):
        if shown >= 3:
            break
        j = header.index(name)
        cells = [r[j] if j < len(r) else "" for r in raw]

        best_v, best_gap, best_rate, best_cnt = None, -1.0, 0.0, 0
        for v in sorted(set(cells)):
            m = np.array([c == v for c in cells], dtype=bool)
            cnt = int(m.sum())
            if cnt < _MIN_SUPPORT:
                continue
            rate = float(in_front[m].mean())
            gap = abs(rate - base)
            if gap > best_gap:
                best_v, best_gap, best_rate, best_cnt = v, gap, rate, cnt

        if best_v is None or best_gap == 0.0:
            continue
        direction = "more often" if best_rate > base else "less often"
        lines.append(
            f"- {name} = {best_v!r}: {best_rate:.0%} of the {best_cnt} builds with this "
            f"value are good, so good builds have it {direction} than the {base:.0%} baseline."
        )
        shown += 1

    if shown == 0:
        lines.append("- No single flag value separates good builds from the rest by enough to report.")

    lines.append(
        "Check: each line can be recomputed by counting rows in the training file. "
        "With a small sample, treat these as leads to test, not established effects."
    )
    return "\n".join(lines)


def why(train_csv, row) -> str:
    """One or two sentences saying why this build is rated good or bad.

    If the row carries its goal values, the rating is exact: it is checked
    against the training builds. Otherwise the rating is a model estimate
    from step2, and the sentence says so.
    """
    header, raw = _raw(train_csv)
    goals = _goal_names(header)
    if not goals:
        return "Bad: no goal columns are defined, so this build cannot be rated."

    _, _, goal_names, G, n = step1._load(train_csv)
    vals = {name: _num(row.get(name)) for name in goal_names}

    if n > 0 and all(math.isfinite(v) for v in vals.values()):
        sign = np.array([-1.0 if name.endswith("+") else 1.0 for name in goal_names])
        g = sign * np.array([vals[name] for name in goal_names], dtype=float)
        dominators = np.all(G <= g, axis=1) & np.any(G < g, axis=1)
        k = int(dominators.sum())
        if k:
            return (
                f"Bad: {k} of the {n} training builds are at least as good on every goal "
                "and strictly better on at least one, so this build is dominated."
            )
        return (
            f"Good: no one of the {n} training builds is at least as good on every goal "
            "and strictly better on one, so this build is Pareto-optimal on the training data."
        )

    # No usable goal values: fall back to the model estimate.
    inputs_only = {k: v for k, v in row.items() if k not in goal_names}
    estimates = step2.guess(train_csv, inputs_only)
    better, total = 0, 0
    parts = []
    for name in goal_names:
        if name not in estimates:
            continue
        est, lo, hi = estimates[name]
        j = header.index(name)
        observed = np.array([_num(r[j]) if j < len(r) else math.nan for r in raw], dtype=float)
        observed = observed[np.isfinite(observed)]
        if observed.size == 0:
            continue
        med = float(np.median(observed))
        minimise = name.endswith("-")
        ok = est < med if minimise else est > med
        better += int(ok)
        total += 1
        parts.append(f"{name} estimated {est:.4g} (range {lo:.4g} to {hi:.4g}) vs training median {med:.4g}")

    if total == 0:
        return "Unrated: the row has no goal values and the model has no usable estimates."
    verdict = "Good" if better * 2 > total else "Bad"
    return (
        f"{verdict} (model estimate, no measured goals): " + "; ".join(parts)
        + f"; better than the median on {better} of {total} goals."
    )

