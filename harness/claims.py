"""Test win conditions 1-3 of docs/claim.md on results/results.csv (+ results/t7.csv), using ezr's `same`.

    python3 harness/claims.py

`same(xs, ys)` is True when Cliff's delta AND Kolmogorov-Smirnov both call two samples
indistinguishable; a difference counts as certified only when `same` is False.
Repeat 0 rows (smoke tests) are left out. T7 (by hand) has one run, repeat 1, from
harness/t7.py; until that file exists every T7 cell reads "no data".

Condition 1, bars fall: per domain and treatment (7, 2, 4, 6), new_loc of the domain's first
  five steps vs its last five, pooled over repeats. Holds if last < first and certified.
Condition 2, reuse beats no-reuse: per library, new_loc per step of the reuse twin vs the
  no-reuse twin, per domain and overall. Holds if reuse < no-reuse, certified, and
  reuse is not worse on correctness: neither its ran_ok rate nor its beats-baseline rate
  per step is lower by a certified difference.
Condition 3, transfer: domains 2 and 3 each need under half of domain 1's new code (T7).
  Ratio = median per-trial domain total / domain 1's. Certified by `same` on the per-trial
  domain totals (LLM treatments, 3-5 runs) or, for T7's single run, on its ten per-step
  new_loc values per domain. Holds (T7 only) if ratio < 0.5 and certified less. The LLM
  rows are the same evidence, reported but not part of the condition.
"""
import csv
import os
import re
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "libs"))
import ezr  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "results.csv")
DOMAINS = {"ssw": range(1, 11), "players": range(11, 21), "marketing": range(21, 31)}
TWINS = {"python": ("1", "2"), "sklearn": ("3", "4"), "ezr": ("5", "6")}
C1_TREATMENTS = ("7", "2", "4", "6")
ALL = ("1", "2", "3", "4", "5", "6", "7")


def rows():
    """results.csv with fix steps re-scored (harness/rescore_fix.py), plus T7 (harness/t7.py)."""
    sys.path.insert(0, HERE)
    from rescore_fix import overlay
    from t7 import with_t7
    with open(RESULTS, newline="") as f:
        return with_t7(overlay([r for r in csv.DictReader(f) if r["repeat"] != "0"]))


def beats(r):
    if not r["score"]:
        return None
    s, b = float(r["score"]), float(r["baseline"])
    return s < b if r["better"] == "lower" else s > b


def verdict(xs, ys):
    """'less' / 'more' if xs differ from ys (certified), else 'tie'."""
    if len(xs) < 2 or len(ys) < 2:
        return "n/a"
    if ezr.same(xs, ys):
        return "tie"
    return "less" if st.mean(xs) < st.mean(ys) else "more"


def loc(rs, t, steps):
    return [int(r["new_loc"]) for r in rs if r["treatment"] == t and int(r["step"]) in steps]


def per_step(rs, t, steps, f):
    """One 0/1 outcome per step row, like new_loc (claim: "correctness per step"); None skipped.
    Per-trial rates would leave only 3-5 heavily tied values, where one failure in 50
    steps already pushes Cliff's delta past 0.197."""
    out = []
    for r in rs:
        if r["treatment"] == t and int(r["step"]) in steps:
            v = f(r)
            if v is not None:
                out.append(float(v))
    return out


def reps(rs, t, steps):
    return len({r["repeat"] for r in rs if r["treatment"] == t and int(r["step"]) in steps})


def domain_totals(rs, t, d):
    """Per-trial new_loc totals over a domain's ten steps (complete trials only)."""
    by = {}
    for r in rs:
        if r["treatment"] == t and int(r["step"]) in DOMAINS[d]:
            by.setdefault(r["repeat"], []).append(int(r["new_loc"]))
    return [sum(v) for v in by.values() if len(v) == 10]


# ---------------------------------------------------------------- the three conditions

def c1_cells(rs):
    """[{t, d, reps, first, last, v, holds}]; holds is None without data."""
    out = []
    for t in C1_TREATMENTS:
        for d, steps in DOMAINS.items():
            first, last = loc(rs, t, steps[:5]), loc(rs, t, steps[5:])
            if not first or not last:
                out.append(dict(t=t, d=d, reps=0, first=None, last=None, v="no data", holds=None))
                continue
            v = verdict(last, first)
            out.append(dict(t=t, d=d, reps=reps(rs, t, steps), first=st.mean(first),
                            last=st.mean(last), v=v, holds=v == "less"))
    return out


def c2_cells(rs):
    out = []
    for lib, (a, b) in TWINS.items():
        for d, steps in dict(DOMAINS, overall=range(1, 31)).items():
            la, lb = loc(rs, a, steps), loc(rs, b, steps)
            if not la or not lb:
                out.append(dict(lib=lib, d=d, holds=None))
                continue
            oka = per_step(rs, a, steps, lambda r: r["ran_ok"] == "True")
            okb = per_step(rs, b, steps, lambda r: r["ran_ok"] == "True")
            bba, bbb = per_step(rs, a, steps, beats), per_step(rs, b, steps, beats)
            v, vok, vbb = verdict(lb, la), verdict(okb, oka), verdict(bbb, bba)
            out.append(dict(lib=lib, d=d, ra=reps(rs, a, steps), rb=reps(rs, b, steps),
                            la=st.mean(la), lb=st.mean(lb), v=v, oka=st.mean(oka),
                            okb=st.mean(okb), vok=vok, bba=st.mean(bba), bbb=st.mean(bbb),
                            vbb=vbb, holds=v == "less" and vok != "less" and vbb != "less"))
    return out


IMPORT = re.compile(r"^\s*(?:from|import)\s+step(\d+)\b", re.M)


def imports_earlier(rs, t, d):
    """Share of an LLM treatment's domain-d steps whose code imports an earlier domain's
    step (read from the trial tags). None for T7 or domain 1."""
    lo = DOMAINS[d][0]
    if t == "7" or lo == 1:
        return None
    hits = n = 0
    for r in rs:
        k = int(r["step"])
        if r["treatment"] != t or k not in DOMAINS[d]:
            continue
        code = subprocess.run(["git", "show", f"t{t}-r{r['repeat']}-step{k}:trial/step{k}.py"],
                              cwd=ROOT, capture_output=True, text=True).stdout
        n += 1
        hits += any(int(j) < lo for j in IMPORT.findall(code))
    return hits / n if n else None


def c3_cells(rs, with_imports=True):
    """[{t, d, d1, dk, ratio, v, imports, holds}] for domains 2 and 3; holds only for T7."""
    out = []
    for t in ALL:
        d1 = domain_totals(rs, t, "ssw")
        for d in ("players", "marketing"):
            dk = domain_totals(rs, t, d)
            if not d1 or not dk:
                out.append(dict(t=t, d=d, holds=None, v="no data"))
                continue
            ratio = st.median(dk) / st.median(d1)
            v = (verdict(loc(rs, t, DOMAINS[d]), loc(rs, t, DOMAINS["ssw"])) if t == "7"
                 else verdict(dk, d1))
            out.append(dict(t=t, d=d, d1=st.median(d1), dk=st.median(dk), ratio=ratio, v=v,
                            imports=imports_earlier(rs, t, d) if with_imports else None,
                            holds=(ratio < 0.5 and v == "less") if t == "7" else None))
    return out


def tally(cells):
    """(held, counted) over cells whose holds is not None."""
    known = [c for c in cells if c["holds"] is not None]
    return sum(c["holds"] for c in known), len(known)


# ---------------------------------------------------------------- printing

def condition1(rs):
    print("## Condition 1: bars fall (new code, first five steps vs last five, per domain)\n")
    print(f"{'treatment':10} {'domain':10} {'reps':>4} {'first5 mean':>11} {'last5 mean':>10}  verdict")
    cells = c1_cells(rs)
    for c in cells:
        if c["holds"] is None:
            print(f"T{c['t']:9} {c['d']:10} {0:>4} {'':>11} {'':>10}  no data")
            continue
        v = c["v"]
        print(f"T{c['t']:9} {c['d']:10} {c['reps']:>4} {c['first']:11.1f} {c['last']:10.1f}  "
              f"{'HOLDS (falls)' if v == 'less' else 'rises' if v == 'more' else v}")
    return cells


def condition2(rs):
    print("\n## Condition 2: reuse beats no-reuse (new code per step, and correctness)\n")
    print(f"{'library':8} {'domain':10} {'reps':>9} {'loc no-reuse':>12} {'loc reuse':>9} "
          f"{'loc':>5} {'ran_ok':>13} {'ok-verdict':>10} {'beats-base':>13} {'bb-verdict':>10}  holds?")
    cells = c2_cells(rs)
    for c in cells:
        if c["holds"] is None:
            print(f"{c['lib']:8} {c['d']:10} no data")
            continue
        print(f"{c['lib']:8} {c['d']:10} {c['ra']}v{c['rb']:<7} "
              f"{c['la']:12.1f} {c['lb']:9.1f} {c['v']:>5} "
              f"{c['oka']:.2f}v{c['okb']:.2f}{'':>4} {c['vok']:>10} "
              f"{c['bba']:.2f}v{c['bbb']:.2f}{'':>4} {c['vbb']:>10}  {'YES' if c['holds'] else 'no'}")
    return cells


def condition3(rs):
    print("\n## Condition 3: transfer (median new code per domain vs domain 1; T7 decides)\n")
    print(f"{'treatment':10} {'domain':10} {'D1':>6} {'Dk':>6} {'ratio':>6} {'vs D1':>6} "
          f"{'imports':>8}  holds?")
    cells = c3_cells(rs)
    for c in cells:
        if c["v"] == "no data":
            print(f"T{c['t']:9} {c['d']:10} no data")
            continue
        imp = "" if c["imports"] is None else f"{100 * c['imports']:.0f}%"
        h = "" if c["holds"] is None else ("YES" if c["holds"] else "no")
        print(f"T{c['t']:9} {c['d']:10} {c['d1']:6.0f} {c['dk']:6.0f} {c['ratio']:6.2f} "
              f"{c['v']:>6} {imp:>8}  {h}")
    return cells


def main():
    rs = rows()
    c1, c2, c3 = condition1(rs), condition2(rs), condition3(rs)
    print("\nverdict columns: 'less' = reuse/last-five certified lower than its comparison; "
          "'tie' = `same` cannot tell them apart; ran_ok and beats-base are per-step pass rates.")
    for name, cells in (("Condition 1", c1), ("Condition 2", c2), ("Condition 3 (T7)", c3)):
        held, n = tally(cells)
        miss = [(c.get("t") or c.get("lib"), c["d"]) for c in cells
                if c["holds"] is None and (name != "Condition 3 (T7)" or c["t"] == "7")]
        print(f"{name}: holds in {held}/{n} cells with data"
              + (f"; no data for {miss}" if miss else ""))


if __name__ == "__main__":
    main()
