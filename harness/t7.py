"""Score treatment 7 (written by hand) from its step tags -> results/t7.csv.   No LLM calls.

    python3 harness/t7.py                  # every tag step1..step30 that exists
    python3 harness/t7.py --prefix t7-step # if T7's tags are named t7-step1, t7-step2, ...

T7 has one run (repeat 1). For each step tag N, its src/ and domains/ are checked out into
a temp dir and domains/<domain>/stepN.py is scored by harness/score.py on the shared split,
with the same SCORE_TIMEOUT as the LLM runs. new_loc is the lines added under src/ and
domains/ since tag N-1 (harness/loc.py; tag 0 is the empty scaffold), as docs/claim.md says.

results/t7.csv is rewritten in full on every run; results/results.csv (the LLM runs) is
never touched. claims.py, external.py and harness/make_figs.py read both via `with_t7`.

Tags must be ancestors of HEAD: the old `step1`..`step30` tags from origin/ladders are not
T7 and are refused.
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from harness import contracts as c     # noqa: E402
from harness import loc as L           # noqa: E402

OUT = os.path.join(ROOT, "results", "t7.csv")
FIELDS = ["domain", "treatment", "repeat", "step", "skill", "new_loc", "ran_ok", "score",
          "baseline", "better", "seconds", "cost_usd", "input_tokens", "output_tokens",
          "session_id", "model", "harness_sha", "when", "extra"]
SCORE_TIMEOUT = 900          # same limit as harness/run.py


def with_t7(rows):
    """LLM rows plus T7's rows (if results/t7.csv exists)."""
    if not os.path.exists(OUT):
        return rows
    with open(OUT, newline="") as f:
        return rows + list(csv.DictReader(f))


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def domain_of(n):
    return c.DOMAIN_ORDER[(n - 1) // 10]


def score_tag(tag, n):
    domain = domain_of(n)
    with tempfile.TemporaryDirectory() as tmp:
        blob = subprocess.run(["git", "archive", tag, "--", "src", "domains"], cwd=ROOT,
                              capture_output=True).stdout
        if not blob:
            return c.result(False, error=f"{tag} has no src/ or domains/")
        tarfile.open(fileobj=io.BytesIO(blob)).extractall(tmp, filter="data")
        # domains/<domain>/stepN.py, or flat domains/stepN.py (steps are numbered 1..30 anyway)
        code = next((d for d in (os.path.join(tmp, "domains", domain), os.path.join(tmp, "domains"))
                     if os.path.exists(os.path.join(d, f"step{n}.py"))), None)
        if code is None:
            return c.result(False, error=f"{tag} has no domains/[{domain}/]step{n}.py")
        try:
            p = subprocess.run([sys.executable, os.path.join(HERE, "score.py"), "--domain",
                                domain, "--step", str(n), "--code", code,
                                "--path", os.path.join(tmp, "src"), "--path", tmp],
                               cwd=ROOT, capture_output=True, text=True, timeout=SCORE_TIMEOUT)
            return json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            return c.result(False, error=f"timed out after {SCORE_TIMEOUT}s")
        except (IndexError, ValueError):
            return c.result(False, error=f"scorer gave no result: {p.stderr[-500:]}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prefix", default="step", help="T7 tag prefix (tags <prefix>0..30)")
    a = p.parse_args()
    tags = set(git("tag", "--list", f"{a.prefix}*").stdout.split())
    sha = git("rev-parse", "--short", "HEAD").stdout.strip()
    rows, prev = [], f"{a.prefix}0"
    if prev not in tags:
        sys.exit(f"no {prev} tag (the empty scaffold); nothing to diff against")
    for n in range(1, 31):
        tag = f"{a.prefix}{n}"
        if tag not in tags:
            continue
        if git("merge-base", "--is-ancestor", tag, "HEAD").returncode != 0:
            print(f"{tag:10} skipped: not in HEAD's history (an origin/ladders tag?), so not T7",
                  flush=True)
            continue
        if f"{a.prefix}{n - 1}" not in tags:
            sys.exit(f"{tag} exists but {a.prefix}{n - 1} does not; new_loc needs both")
        t0 = time.time()
        s = score_tag(tag, n)
        secs = round(time.time() - t0, 1)
        new = L.loc(tag) - L.loc(f"{a.prefix}{n - 1}")
        rows.append(dict(domain=domain_of(n), treatment="7", repeat="1", step=n,
                         skill=c.step_of(domain_of(n), n), new_loc=new, ran_ok=s["ok"],
                         score="" if s.get("score") is None else s["score"],
                         baseline="" if s.get("baseline") is None else s["baseline"],
                         better=s.get("better") or "", seconds=secs, cost_usd="",
                         input_tokens="", output_tokens="", session_id="", model="by hand",
                         harness_sha=sha, when=time.strftime("%Y-%m-%d %H:%M:%S"),
                         extra=json.dumps(s.get("extra", {}), default=str)))
        print(f"{tag:10} {rows[-1]['skill']:9} {new:5d} lines  ok={s['ok']}  "
              f"score={s.get('score')}  {secs}s", flush=True)
        if not s["ok"]:
            print(f"           {s.get('extra', {}).get('error', '')}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(OUT, ROOT)}: {len(rows)} T7 steps")


if __name__ == "__main__":
    main()
