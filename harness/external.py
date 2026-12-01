"""External metrics: what each skill's client actually gets, compared across treatments.

    python3 harness/external.py              # tables -> results/external.md
    python3 harness/external.py --certify    # first re-run each trial's certify code (no LLM)

Internal metrics (new LOC, tokens, $, minutes, crashes) describe the build. External metrics
describe what the client gets: is the pick good, is the guess close, is the verdict right.
The harness scorer (harness/contracts.py) already measures one per skill; this file names
them, adds the second numbers the scorer keeps in `extra`, and ranks treatments with ezr's
`same`.

Rules:
- A step that crashed or broke its contract gives the client nothing better than the
  step's baseline, so its primary metric counts as the baseline (not dropped: dropping
  would reward crashy treatments). Secondary metrics skip such steps.
- justify and race have no external score: justify needs a human judge, and race reports
  numbers the code computed about itself. They are listed, not ranked.
- Ranking. Each skill runs once per domain, so a domain cell holds only 3-5 values per
  treatment, too few for KS to ever certify. So per (domain, step) each trial's primary
  metric becomes its *standing*: the fraction of all other trials of that step it beats
  (ties count half; 1 = best). Standings pool over the three domains (9-15 per treatment
  per skill), or over every scored skill (~120 per treatment) for the overall rank.
  Treatments sort by median standing; a new rank starts when `same` says a treatment
  differs from the best member of the current rank.
"""
import argparse
import csv
import json
import os
import random
import statistics as st
import subprocess
import sys
import tarfile
import tempfile
import io
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "libs"))
import ezr  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "results.csv")
CERTIFY = os.path.join(ROOT, "results", "certify_split.csv")
OUT = os.path.join(ROOT, "results", "external.md")
DOM = ["ssw", "players", "marketing"]
STEP0 = {"ssw": 0, "players": 10, "marketing": 20}
NAME = {"1": "T1 Python", "2": "T2 Python+reuse", "3": "T3 sklearn", "4": "T4 sklearn+reuse",
        "5": "T5 ezr", "6": "T6 ezr+reuse", "7": "T7 by hand"}


def num(x):
    return None if x in ("", None) else float(x)


def regret(r, x):
    return num(r["score"]) - x["best_possible"] if r["score"] else None


# skill -> (primary metric name, what it means, better), [(secondary name, getter, better)]
METRICS = {
    "remember": (("pick quality", "mean distance-to-heaven of the rows flagged as best "
                  "(0 = best on every goal); baseline = mean of all rows", "lower"), []),
    "guess": (("MAE", "mean |guess - truth| per goal on the 200 test rows, as a fraction of "
               "the goal's range; baseline = always guess the train mean", "lower"),
              [("hit rate", lambda r, x: x.get("coverage"), "higher")]),
    "certify": (("error rate", "wrong verdicts on 40 synthetic pairs, half A/A (no real "
                 "difference), half with a 1-sd shift; baseline = coin toss", "lower"),
                [("false alarm", None, "lower"), ("miss", None, "lower")]),
    "flow": (("kept quality", "mean distance-to-heaven of the streamed test rows it chose "
              "to keep; baseline = keep everything", "lower"),
             [("drift caught", lambda r, x: float(x.get("drift_hit", 0)), "higher"),
              ("drift false alarm", lambda r, x: float(x.get("false_alarm", 0)), "lower")]),
    "blame": (("blame accuracy", "how much the 3 inputs it blames really move "
               "distance-to-heaven on the test rows; baseline = an average input", "higher"), []),
    "choose": (("pick quality", "distance-to-heaven of its pick after labelling only 30 "
                "rows; baseline = best of 30 random labels", "lower"),
               [("regret", regret, "lower")]),
    "fix": (("after-fix quality", "distance-to-heaven of the 10 worst test rows after its "
             "fix: the measured row if the fixed inputs exist, else the mean of the 5 nearest "
             "rows (amended 2026-11-27); baseline = the same estimate before the fix", "lower"),
            [("values changed", lambda r, x: x.get("mean_changes"), "lower")]),
    "spot": (("precision@10", "of its 10 most suspicious rows, the share that are really "
              "planted glitches (10 planted, so also recall@10); baseline = random", "higher"),
             []),
}
# Shown but not counted in rank-1 counts or the overall rank: every treatment is at or near
# the best possible score, so ranks there rest on one or two outlier runs.
CEILING = {"certify": "1-sd shift with 30 samples is too easy: 1 error in 40 for most runs"}
UNSCORED = {"justify": "needs a human judge; we only count columns mentioned",
            "race": "self-reported by the code under test, so not independent"}


def rows():
    """results.csv, with fix steps re-scored by the amended scorer (harness/rescore_fix.py)."""
    from rescore_fix import overlay
    with open(RESULTS, newline="") as f:
        return overlay([r for r in csv.DictReader(f) if r["repeat"] != "0"])


def ok(r):
    return r["ran_ok"] == "True" and r["score"] != ""


BASE = {}   # (domain, step) -> baseline; a crash records none, the split fixes it per step
RANKS = {}  # skill -> {treatment: rank}, filled by report() for the slide figure


def primary(r):
    if ok(r):
        return num(r["score"])
    return BASE.get((r["domain"], r["step"]))


# ---------------------------------------------------------------- certify, re-run

def certify_one(code_dir, n):
    """Same 40 pairs, same seed, as contracts.score_certify; counts the two error kinds."""
    sys.path.insert(0, code_dir)
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"step{n}", os.path.join(code_dir, f"step{n}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from harness.contracts import SEED
    rng, fa, miss = random.Random(SEED), 0, 0
    for i in range(40):
        shift = 0 if i % 2 == 0 else 1.0
        xs = [rng.gauss(10, 1) for _ in range(30)]
        ys = [rng.gauss(10 + shift, 1) for _ in range(30)]
        said_same = bool(m.same(xs, ys))
        fa += shift == 0 and not said_same
        miss += shift != 0 and said_same
    return {"false_alarm": fa / 20, "miss": miss / 20}


def rerun_certify(rs):
    out = []
    for r in rs:
        if r["skill"] != "certify" or r["treatment"] == "7":
            continue
        tag = f"t{r['treatment']}-r{r['repeat']}-step{r['step']}"
        with tempfile.TemporaryDirectory() as tmp:
            blob = subprocess.run(["git", "archive", tag, "trial"], cwd=ROOT,
                                  capture_output=True).stdout
            if not blob:
                print("no tag", tag)
                continue
            tarfile.open(fileobj=io.BytesIO(blob)).extractall(tmp, filter="data")
            p = subprocess.run([sys.executable, __file__, "--one", os.path.join(tmp, "trial"),
                                r["step"]], cwd=ROOT, capture_output=True, text=True, timeout=120)
        try:
            got = json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            got = {"false_alarm": "", "miss": ""}
        check = "" if not r["score"] or got["miss"] == "" else \
            abs((got["false_alarm"] + got["miss"]) / 2 - float(r["score"])) < 1e-9
        out.append(dict(treatment=r["treatment"], repeat=r["repeat"], step=r["step"],
                        domain=r["domain"], **got, matches_recorded=check))
        print(tag, got, "matches" if check else "MISMATCH" if check is False else "")
    with open(CERTIFY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def certify_split():
    if not os.path.exists(CERTIFY):
        return {}
    with open(CERTIFY, newline="") as f:
        return {(r["treatment"], r["repeat"], r["step"]): r for r in csv.DictReader(f)}


# ---------------------------------------------------------------- stats

def standing(vals, better):
    """value -> fraction of the other values it beats (ties half). 1 = best."""
    out = []
    for i, v in enumerate(vals):
        w = sum((u > v if better == "lower" else u < v) + 0.5 * (u == v)
                for j, u in enumerate(vals) if j != i)
        out.append(w / max(1, len(vals) - 1))
    return out


def rank(groups):
    """{treatment: [standings]} -> [(rank, treatment, median)], best first."""
    order = sorted(groups, key=lambda t: -st.median(groups[t]))
    out, r, lead = [], 1, None
    for t in order:
        if lead is not None and not ezr.same(groups[lead], groups[t]):
            r, lead = r + 1, t
        lead = lead or t
        out.append((r, t, st.median(groups[t])))
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def fmt(x, pct=False):
    if x is None:
        return "–"
    return f"{round(100 * x)}%" if pct else f"{x:.2f}"


T7_STANDING = {}  # skill -> [T7's share of LLM trials beaten, one per domain], for the slides


def t7_section(by):
    """T7 (one hand-written run) against the LLM trials at the same step.

    Kept out of the LLM pools on purpose: one run cannot be ranked by `same` against 4-5, and
    adding it to a pool would shift every LLM standing. Instead: the share of LLM trials at the
    same (domain, step) that T7 beats, ties counting half, on the same primary metric."""
    from t7 import OUT as T7_OUT
    if not os.path.exists(T7_OUT):
        return []
    with open(T7_OUT, newline="") as f:
        t7 = [r for r in csv.DictReader(f)]
    L = ["", "## T7 (by hand, one run) against the LLM trials at the same step", "",
         "Share of T1-T6 trials at the same step that T7 beats (ties half). One run, so this is "
         "a standing, not a `same`-certified rank.", "",
         "| Skill | Domain | T7 | LLM median | Baseline | T7 beats |", "|---|---|---|---|---|---|"]
    for r in t7:
        sk, d = r["skill"], r["domain"]
        if sk not in METRICS:
            continue
        better = METRICS[sk][0][2]
        mine = primary(r)
        others = [primary(o) for o in by[(d, sk)]]
        others = [o for o in others if o is not None]
        if mine is None or not others:
            continue
        share = sum((mine < o if better == "lower" else mine > o) + 0.5 * (mine == o)
                    for o in others) / len(others)
        T7_STANDING.setdefault(sk, []).append(share)
        pct = sk in ("certify", "spot")
        label = f"{sk} (ceiling)" if sk in CEILING else sk
        L.append(f"| {label} | {d} | {fmt(mine, pct)} | {fmt(med(others), pct)} | "
                 f"{fmt(num(r['baseline']), pct)} | {round(100 * share)}% |")
    return L


# ---------------------------------------------------------------- report

def report(rs, quiet=False):
    """Write results/external.md; return {skill: {treatment: rank}} (RANKS)."""
    split = certify_split()
    ts = sorted({r["treatment"] for r in rs})
    by = defaultdict(list)                     # (domain, skill) -> rows
    for r in rs:
        by[(r["domain"], r["skill"])].append(r)
        if r["baseline"]:
            BASE.setdefault((r["domain"], r["step"]), num(r["baseline"]))
    for key, rr in by.items():                 # standing within each (domain, step)
        sk = key[1]
        if sk in METRICS:
            for r, s in zip(rr, standing([primary(r) for r in rr], METRICS[sk][0][2])):
                r["standing"] = s

    L = ["# External metrics", "",
         "Generated by `python3 harness/external.py` from `results/results.csv` "
         "(repeat 0 excluded). No LLM calls.", "",
         "Internal metrics describe the build (LOC, tokens, $, minutes, crashes). External "
         "metrics describe what the client gets. A crashed step counts as the baseline.", "",
         "## What each skill's external metric means", "",
         "| Skill | Metric | Better | Meaning | Also reported |", "|---|---|---|---|---|"]
    for sk, ((name, mean_, better), sec) in METRICS.items():
        L.append(f"| {sk} | {name} | {better} | {mean_} | {', '.join(s[0] for s in sec) or '–'} |")
    for sk, why in UNSCORED.items():
        L.append(f"| {sk} | none | – | {why} | – |")

    L += ["", "## Median per treatment and domain (primary metric; baseline in last column)", ""]
    L += ["| Skill | Domain | " + " | ".join(NAME[t] for t in ts) + " | Baseline |",
          "|---|---|" + "---|" * (len(ts) + 1)]
    for sk in METRICS:
        for d in DOM:
            rr = by[(d, sk)]
            cells = [fmt(med(primary(r) for r in rr if r["treatment"] == t),
                         pct=sk in ("certify", "spot")) for t in ts]
            base = fmt(med(num(r["baseline"]) for r in rr), pct=sk in ("certify", "spot"))
            L.append(f"| {sk} | {d} | " + " | ".join(cells) + f" | {base} |")

    L += ["", "## Secondary external metrics (median; crashed steps skipped)", ""]
    L += ["| Skill | Metric | Better | " + " | ".join(NAME[t] for t in ts) + " |",
          "|---|---|---|" + "---|" * len(ts)]
    for sk, (_, sec) in METRICS.items():
        for name, get, better in sec:
            cells = []
            for t in ts:
                xs = []
                for d in DOM:
                    for r in by[(d, sk)]:
                        if r["treatment"] != t or not ok(r):
                            continue
                        if get is None:
                            s = split.get((r["treatment"], r["repeat"], r["step"]))
                            v = num(s[name.replace(" ", "_")]) if s else None
                        else:
                            v = get(r, json.loads(r["extra"] or "{}"))
                        xs.append(v)
                pct = name in ("hit rate", "false alarm", "miss", "drift caught",
                               "drift false alarm")
                cells.append(fmt(med(xs) if name not in ("drift caught", "drift false alarm")
                                 else (st.mean(x for x in xs if x is not None)
                                       if any(x is not None for x in xs) else None), pct))
            L.append(f"| {sk} | {name} | {better} | " + " | ".join(cells) + " |")
    if not split:
        L.append("\n(certify false alarm / miss: run with `--certify` first.)")

    L += ["", "## Ranks (ezr `same` on standings pooled over the three domains; 1 = best)", "",
          "| Skill | " + " | ".join(NAME[t] for t in ts) + " |", "|---|" + "---|" * len(ts)]
    firsts = defaultdict(int)
    for sk in METRICS:
        g = {t: [r["standing"] for d in DOM for r in by[(d, sk)] if r["treatment"] == t]
             for t in ts}
        rk = {t: r for r, t, _ in rank({t: v for t, v in g.items() if len(v) >= 2})}
        RANKS[sk] = rk
        for t, r in rk.items():
            firsts[t] += r == 1 and sk not in CEILING
        label = f"{sk} (ceiling, not counted)" if sk in CEILING else sk
        L.append(f"| {label} | " + " | ".join(str(rk.get(t, "–")) for t in ts) + " |")
    counted = len(METRICS) - len(CEILING)
    L.append("| **rank-1 count** | " + " | ".join(f"**{firsts[t]}** / {counted}"
                                                  for t in ts) + " |")
    L += [""] + [f"Ceiling: {sk}: {why}." for sk, why in CEILING.items()]

    L += ["", "## Overall rank (standings pooled over every counted skill and domain)", "",
          "| Rank | Treatment | Median standing | n |", "|---|---|---|---|"]
    g = {t: [r["standing"] for r in rs if r["treatment"] == t and "standing" in r
             and r["skill"] not in CEILING] for t in ts}
    for r, t, m in rank(g):
        L.append(f"| {r} | {NAME[t]} | {m:.2f} | {len(g[t])} |")

    L += ["", "## Twins on external quality (does reuse cost the client anything?)", "",
          "| Library | No reuse (median standing) | Reuse | `same` verdict |", "|---|---|---|---|"]
    for lib, (a, b) in {"python": ("1", "2"), "sklearn": ("3", "4"), "ezr": ("5", "6")}.items():
        if g.get(a) and g.get(b):
            v = "tie" if ezr.same(g[a], g[b]) else (
                "reuse better" if st.median(g[b]) > st.median(g[a]) else "reuse worse")
            L.append(f"| {lib} | {st.median(g[a]):.2f} | {st.median(g[b]):.2f} | {v} |")
    L += t7_section(by)
    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")
    if not quiet:
        print("\n".join(L))
    return RANKS


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--one":     # child process: one certify step
        sys.path.insert(0, ROOT)
        sys.path.append(os.path.join(HERE, "libs"))
        print(json.dumps(certify_one(sys.argv[2], int(sys.argv[3]))))
        return
    p = argparse.ArgumentParser()
    p.add_argument("--certify", action="store_true", help="re-run each trial's certify code")
    a = p.parse_args()
    rs = rows()
    if a.certify:
        rerun_certify(rs)
    report(rs)


if __name__ == "__main__":
    main()
