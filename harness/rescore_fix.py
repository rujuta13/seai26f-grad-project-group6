"""Re-score every trial's saved `fix` code with the amended scorer (docs/claim.md, 2026-11-27).

    python3 harness/rescore_fix.py        # -> results/fix_rescore.csv   (no LLM calls)

results/results.csv is never rewritten. Analyses that want the amended numbers call
`overlay(rows)`, which swaps in the re-scored score/baseline/extra for fix steps.
Each trial's code comes from its git tag (t<T>-r<R>-step<N>); the scorer also recomputes
the first version's number (extra.after_v1), which must equal the recorded score.
"""
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results", "results.csv")
OUT = os.path.join(ROOT, "results", "fix_rescore.csv")
FIELDS = ["domain", "treatment", "repeat", "step", "ran_ok", "score", "baseline", "extra",
          "v1_matches_recorded"]


SCORE_TIMEOUT = 900          # same limit the runner used (harness/run.py)


def one(r):
    tag = f"t{r['treatment']}-r{r['repeat']}-step{r['step']}"
    with tempfile.TemporaryDirectory() as tmp:
        blob = subprocess.run(["git", "archive", tag, "trial"], cwd=ROOT,
                              capture_output=True).stdout
        if not blob:
            print("no tag", tag, flush=True)
            return None
        tarfile.open(fileobj=io.BytesIO(blob)).extractall(tmp, filter="data")
        try:
            p = subprocess.run([sys.executable, os.path.join(HERE, "score.py"), "--domain",
                                r["domain"], "--step", r["step"], "--code",
                                os.path.join(tmp, "trial")], cwd=ROOT,
                               capture_output=True, text=True, timeout=SCORE_TIMEOUT)
            got = json.loads(p.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, IndexError, ValueError) as e:
            got = {"ok": False, "score": None, "baseline": None,
                   "extra": {"error": f"rescore: {type(e).__name__}"}}
    x = got.get("extra", {})
    rec = float(r["score"]) if r["score"] else None
    match = "" if rec is None or "after_v1" not in x else abs(x["after_v1"] - rec) < 1e-9
    print(f"{tag:16} {r['domain']:9} old {rec if rec is None else round(rec, 3)} -> "
          f"before {got.get('baseline') and round(got['baseline'], 3)} "
          f"after {got.get('score') and round(got['score'], 3)}  v1 match {match}", flush=True)
    return dict(domain=r["domain"], treatment=r["treatment"], repeat=r["repeat"],
                step=r["step"], ran_ok=got["ok"],
                score="" if got.get("score") is None else got["score"],
                baseline="" if got.get("baseline") is None else got["baseline"],
                extra=json.dumps(x, default=str), v1_matches_recorded=match)


def rescore(workers=8):
    """Resumable: each trial is appended as it finishes; done trials are skipped."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with open(RESULTS, newline="") as f:
        todo = [r for r in csv.DictReader(f) if r["skill"] == "fix" and r["repeat"] != "0"]
    done = set()
    if os.path.exists(OUT):
        with open(OUT, newline="") as f:
            done = {(r["treatment"], r["repeat"], r["step"]) for r in csv.DictReader(f)}
    todo = [r for r in todo if (r["treatment"], r["repeat"], r["step"]) not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f, ThreadPoolExecutor(workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for fut in as_completed([pool.submit(one, r) for r in todo]):
            row = fut.result()
            if row:
                w.writerow(row)
                f.flush()


def overlay(rows):
    """Swap the amended fix scores into rows read from results.csv (in place, returns rows)."""
    if not os.path.exists(OUT):
        return rows
    with open(OUT, newline="") as f:
        new = {(r["treatment"], r["repeat"], r["step"]): r for r in csv.DictReader(f)}
    for r in rows:
        n = new.get((r["treatment"], r["repeat"], r["step"]))
        if r["skill"] == "fix" and n:
            r.update(ran_ok=n["ran_ok"], score=n["score"], baseline=n["baseline"],
                     extra=n["extra"])
    return rows


if __name__ == "__main__":
    rescore()
