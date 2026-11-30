"""step16.py: plain-language justification for the two client questions.

explain(): reasons a manager can check for what makes builds good.
why():     one or two sentences on why a single build is rated good or bad,
           with input attributes a scout can check on video. Every figure is
           a count or median from the training file.
"""

import csv
import math

import numpy as np

import step1
import step2


_MIN_SUPPORT = 3  # a categorical value must appear in this many builds to be discussed


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def _read(train_csv):
    with open(train_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader if any(c.strip() for c in r)]
    return header, raw


def _goal_names(header):
    return [h for h in header if h.endswith("+") or h.endswith("-")]


def _input_columns(header, raw):
    """Return [(name, kind, values)] for every input column.

    kind 'num' -> values is a float array (NaN where missing).
    kind 'cat' -> values is a list of stripped strings.
    """
    cols = []
    for j, name in enumerate(header):
        if name.endswith("+") or name.endswith("-") or name.endswith("X"):
            continue
        cells = [r[j] if j < len(r) else "" for r in raw]
        present = [c.strip() for c in cells if c.strip()]
        if present and all(math.isfinite(_num(c)) for c in present):
            cols.append((name, "num", np.array([_num(c) for c in cells], dtype=float)))
        else:
            cols.append((name, "cat", [c.strip() for c in cells]))
    return cols


def _num_stats(vals, in_front):
    """Good-build median versus all-build median for one numeric column, or None."""
    fin = np.isfinite(vals)
    good = fin & in_front
    if good.sum() == 0 or fin.sum() < 2:
        return None
    all_med = float(np.median(vals[fin]))
    good_med = float(np.median(vals[good]))
    sd = float(vals[fin].std())
    if sd <= 0 or good_med == all_med:
        return None
    direction = 1 if good_med > all_med else -1
    return {
        "good_med": good_med,
        "all_med": all_med,
        "sd": sd,
        "direction": direction,
        "score": abs(good_med - all_med) / sd,
    }


def _cat_table(texts, in_front):
    """{value: (count, share of good builds)} for values seen at least _MIN_SUPPORT times."""
    table = {}
    for v in sorted(set(texts)):
        if v == "":
            continue
        m = np.array([t == v for t in texts], dtype=bool)
        cnt = int(m.sum())
        if cnt >= _MIN_SUPPORT:
            table[v] = (cnt, float(in_front[m].mean()))
    return table


def _good_mask(n, good_idx):
    mask = np.zeros(n, dtype=bool)
    if good_idx:
        mask[good_idx] = True
    return mask


def _row_reasons(header, raw, row, in_front, base, is_good):
    """Checkable input attributes of this row that support its verdict, strongest first."""
    scored = []
    for name, kind, vals in _input_columns(header, raw):
        if kind == "num":
            st = _num_stats(vals, in_front)
            rv = _num(row.get(name))
            if st is None or not math.isfinite(rv):
                continue
            side = (rv - st["good_med"]) * st["direction"]  # >0 means beyond the good median
            support = side if is_good else -side
            if support <= 0:
                continue
            text = (f"{name} is {rv:.4g}, while good builds have a median of "
                    f"{st['good_med']:.4g} (all builds: {st['all_med']:.4g})")
            scored.append((support / st["sd"], text))
        else:
            rv = str(row.get(name, "")).strip()
            table = _cat_table(vals, in_front)
            if rv not in table:
                continue
            cnt, rate = table[rv]
            support = (rate - base) if is_good else (base - rate)
            if support <= 0:
                continue
            text = (f"{name} = {rv!r}, which {rate:.0%} of the {cnt} training builds "
                    f"with this value share as good, against {base:.0%} overall")
            scored.append((support, text))
    scored.sort(key=lambda t: -t[0])
    return [text for _, text in scored[:2]]


def explain(train_csv) -> str:
    """Plain-language reasons for what makes training builds good.

    Every claim is a count or median from the training file that a skeptical
    expert can recompute by hand. These are associations in the sample, not
    proven causes.
    """
    header, raw = _read(train_csv)
    n = len(raw)
    if n == 0:
        return "No training players were provided, so nothing can be explained."

    goals = _goal_names(header)
    if not goals:
        return "No goal columns are defined, so no build can be called good."

    good_idx = step1.best(train_csv)
    if not good_idx:
        return (
            f"None of the {n} training builds can be singled out: no build is "
            f"Pareto-optimal on {', '.join(goals)}, so there is no profile of good builds to show."
        )

    in_front = _good_mask(n, good_idx)
    base = float(in_front.mean())

    numeric, categorical = [], []
    for name, kind, vals in _input_columns(header, raw):
        if kind == "num":
            st = _num_stats(vals, in_front)
            if st is not None:
                numeric.append((st["score"], name, st))
        else:
            table = _cat_table(vals, in_front)
            if table:
                v = max(table, key=lambda k: abs(table[k][1] - base))
                cnt, rate = table[v]
                gap = abs(rate - base)
                if gap > 0:
                    categorical.append((gap, name, v, cnt, rate))

    numeric.sort(key=lambda t: -t[0])
    categorical.sort(key=lambda t: -t[0])

    lines = [
        f"Goals: {', '.join(goals)}. A build is 'good' if no other training build is at "
        "least as good on every goal and strictly better on at least one.",
        f"{len(good_idx)} of {n} training builds ({base:.0%}) meet that test.",
        "Attributes that set good builds apart, strongest first "
        "(every figure is counted from the training file):",
    ]

    shown = 0
    for _, name, st in numeric[:2]:
        direction = "higher" if st["direction"] > 0 else "lower"
        lines.append(
            f"- {name}: the median good build has {st['good_med']:.4g}, against "
            f"{st['all_med']:.4g} across all {n} builds, so good builds tend to be {direction}."
        )
        shown += 1
    for _, name, v, cnt, rate in categorical[:1]:
        direction = "more often" if rate > base else "less often"
        lines.append(
            f"- {name} = {v!r}: {rate:.0%} of the {cnt} builds with this value are good, "
            f"so good builds have it {direction} than the {base:.0%} baseline."
        )
        shown += 1

    if shown == 0:
        lines.append("- No single attribute separates good builds from the rest by enough to report.")

    lines.append(
        "Check: each line can be recomputed by reading the named column in the training file. "
        "With a small sample, treat these as leads to verify on video, not established effects."
    )
    return "\n".join(lines)


def why(train_csv, row) -> str:
    """One or two sentences saying why this build is rated good or bad.

    If the row carries its goal values, the rating is exact and is checked
    against the training builds. Otherwise the rating is a model estimate from
    step2, and the sentence says so. Checkable input attributes are appended.
    """
    header, raw = _read(train_csv)
    n = len(raw)
    goals = _goal_names(header)
    if not goals:
        return "Unrated: no goal columns are defined, so this build cannot be rated."
    if n == 0:
        return "Unrated: the training file has no builds to compare against."

    _, _, goal_names, G, _ = step1._load(train_csv)
    vals = {g: _num(row.get(g)) for g in goal_names}

    is_good = None
    if all(math.isfinite(v) for v in vals.values()):
        sign = np.array([-1.0 if g.endswith("+") else 1.0 for g in goal_names])
        gv = sign * np.array([vals[g] for g in goal_names], dtype=float)
        dominators = int((np.all(G <= gv, axis=1) & np.any(G < gv, axis=1)).sum())
        if dominators:
            is_good = False
            verdict = (
                f"Bad: {dominators} of the {n} training builds are at least as good on every "
                "goal and strictly better on at least one, so this build is dominated."
            )
        else:
            is_good = True
            verdict = (
                f"Good: none of the {n} training builds is at least as good on every goal "
                "and strictly better on one, so this build is Pareto-optimal on the training data."
            )
    else:
        inputs_only = {
            k: v for k, v in row.items()
            if not (k.endswith("+") or k.endswith("-"))
        }
        estimates = step2.guess(train_csv, inputs_only)
        better, total = 0, 0
        for g in goal_names:
            if g not in estimates:
                continue
            est, _, _ = estimates[g]
            j = header.index(g)
            obs = np.array(
                [_num(r[j]) if j < len(r) else math.nan for r in raw], dtype=float
            )
            obs = obs[np.isfinite(obs)]
            if obs.size == 0:
                continue
            med = float(np.median(obs))
            ok = est < med if g.endswith("-") else est > med
            better += int(ok)
            total += 1
        if total == 0:
            verdict = "Unrated: the row has no goal values and the model has no usable estimates."
        else:
            is_good = better * 2 > total
            label = "Good" if is_good else "Bad"
            verdict = (
                f"{label} (model estimate, no measured goals): better than the training "
                f"median on {better} of {total} goals."
            )

    if is_good is None:
        return verdict

    good_idx = step1.best(train_csv)
    if not good_idx:
        return verdict
    in_front = _good_mask(n, good_idx)
    base = float(in_front.mean())
    reasons = _row_reasons(header, raw, row, in_front, base, is_good)
    if not reasons:
        return verdict
    return verdict + " Checkable on video: " + "; ".join(reasons) + "."

