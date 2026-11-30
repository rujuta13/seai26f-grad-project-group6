"""Semantic tests: does each skill give the client an answer that makes sense?

The harness scorers (harness/contracts.py) measure *how well* a step does against a baseline.
These tests ask a plainer question, in the client's terms, and pass or fail: did `choose` find
a fast build, did `spot` flag the customer aged 200, did `fix` leave `inline` alone?

They call the step contracts, so they run on any code that implements them:

    pytest tests/test_semantic.py                                   # T7: domains/*/stepN.py
    SEMANTIC_CODE=.runs/t6-r1/trial pytest tests/test_semantic.py   # any LLM trial

A step whose file does not exist is skipped, not failed.
"""
import glob
import math
import os
import random
import statistics
import sys

import pytest

from harness import contracts as c
from harness import data
from harness import score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.environ.get("SEMANTIC_CODE")
SPLITS = os.path.exists(os.path.join(data.OUT, "ssw-train.csv"))
pytestmark = pytest.mark.skipif(not SPLITS, reason="run `make splits` first")

FIRST = {"ssw": 1, "players": 11, "marketing": 21}
# The goal each client cares about most, the column they would never let us change, and an
# input whose value we can make impossible.
MAIN = {"ssw": "Performance-", "players": "Penalties+", "marketing": "NUMSTOREPURCHASES+"}
FROZEN = {"ssw": "inline", "players": "Age", "marketing": "AGE"}
DOMAINS = list(FIRST)


def where(n):
    """Directory holding stepN.py: SEMANTIC_CODE, else T7's domains/<domain>/ or flat domains/."""
    if CODE:
        return os.path.abspath(CODE)
    hits = (glob.glob(os.path.join(ROOT, "domains", "*", f"step{n}.py"))
            + glob.glob(os.path.join(ROOT, "domains", f"step{n}.py")))
    return os.path.dirname(hits[0]) if hits else None


def step(domain, skill):
    n = FIRST[domain] + c.SKILLS.index(skill)
    d = where(n)
    if not d or not os.path.exists(os.path.join(d, f"step{n}.py")):
        pytest.skip(f"no step{n}.py")
    # ROOT too: T7 code imports `src.moot` and `domains.stepK`
    for p in [ROOT, os.path.join(ROOT, "src")] + glob.glob(os.path.join(ROOT, "domains", "*")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return score.load(d, n)


@pytest.fixture(scope="module", params=DOMAINS)
def env(request, tmp_path_factory):
    e = score.env_for(request.param, str(tmp_path_factory.mktemp(request.param)))
    e["domain"] = request.param
    return e


def better(g, a, b):
    """True if value a is better than b on goal g."""
    return a > b if g.endswith("+") else a < b


def med(xs):
    return statistics.median(xs)


# ---------------------------------------------------------------- remember

def test_remember_best_rows_really_are_good(env):
    """'Which flag sets are fast and light?' The flagged rows must beat the typical row,
    overall and on most goals."""
    m, h, train = step(env["domain"], "remember"), env["heaven"], env["train"]
    best = [i for i in m.best(env["train_csv"]) if 0 <= i < len(train)]
    assert 1 <= len(best) <= len(train) // 20
    assert med(h(train[i]) for i in best) < med(h(r) for r in train)
    gs = c.goals(env["header"])
    wins = sum(better(g, med(train[i][g] for i in best), med(r[g] for r in train)) for g in gs)
    assert wins >= len(gs) / 2, f"best rows better on only {wins} of {len(gs)} goals"


def test_remember_families_group_similar_rows(env):
    """'Show me the families they fall into.' Rows in one family should be more alike in
    their goals than the file as a whole."""
    m, h, train = step(env["domain"], "remember"), env["heaven"], env["train"]
    fam = list(m.families(env["train_csv"]))
    assert len(fam) == len(train) and 2 <= len(set(fam)) <= len(train) // 2
    by = {}
    for f, r in zip(fam, train):
        by.setdefault(f, []).append(h(r))
    within = statistics.mean(statistics.pstdev(v) for v in by.values() if len(v) > 1)
    assert within < statistics.pstdev(h(r) for r in train)


# ---------------------------------------------------------------- guess

def test_guess_tells_good_from_bad_before_measuring(env):
    """'Before I benchmark it, guess how fast it will be.' The guesses for the truly worst
    quarter of test rows must be worse than the guesses for the truly best quarter."""
    m, test, gs = step(env["domain"], "guess"), env["test"], c.goals(env["header"])
    g = MAIN[env["domain"]]
    rows = sorted(test, key=lambda r: r[g], reverse=g.endswith("+"))   # best first
    q = len(rows) // 4
    guess = lambda r: m.guess(env["train_csv"], c.without(r, gs))[g][0]
    top, bottom = [guess(r) for r in rows[:q]], [guess(r) for r in rows[-q:]]
    assert better(g, statistics.mean(top), statistics.mean(bottom))


def test_guess_ranges_are_honest(env):
    """'Tell me how sure you are.' low <= estimate <= high, and the range holds the true
    value at least half the time."""
    m, gs = step(env["domain"], "guess"), c.goals(env["header"])
    hit = n = 0
    for r in env["test"][:50]:
        out = m.guess(env["train_csv"], c.without(r, gs))
        for g in gs:
            est, lo, hi = out[g]
            assert lo <= est <= hi, (g, lo, est, hi)
            hit += lo <= r[g] <= hi
            n += 1
    assert hit / n >= 0.5, f"range held the truth {hit}/{n} times"


# ---------------------------------------------------------------- certify

def test_certify_calls_noise_noise_and_real_gaps_real():
    """'Is that real or just run-to-run noise?' On run-time-sized numbers (around 80,000,
    sd 1,000): two runs of the same setting are the same; a 3-sd speed-up is real."""
    m = step("ssw", "certify")
    rng = random.Random(1)
    a = [rng.gauss(80000, 1000) for _ in range(30)]
    b = [rng.gauss(80000, 1000) for _ in range(30)]
    fast = [rng.gauss(77000, 1000) for _ in range(30)]
    assert m.same(a, a)
    assert m.same(a, b)
    assert not m.same(a, fast)


# ---------------------------------------------------------------- flow

def test_flow_keeps_some_and_the_kept_ones_are_better(env):
    """'As results come in, tell me which are worth keeping.' Keep some, not all, and the
    kept ones must be better than the stream as a whole."""
    m, h, test = step(env["domain"], "flow"), env["heaven"], env["test"]
    keep = list(m.stream(env["train_csv"], test))
    kept = [h(r) for r, k in zip(test, keep) if k]
    assert len(keep) == len(test)
    assert 0 < len(kept) < len(test), f"kept {len(kept)} of {len(test)}"
    assert statistics.mean(kept) < statistics.mean(h(r) for r in test)


def test_flow_warns_when_rows_turn_bad_not_before(env):
    """'Warn me when tonight's results stop looking like last month's.' 100 ordinary rows,
    then 100 of the worst rows in the file: no warning in the first 100, one in the second."""
    m, h = step(env["domain"], "flow"), env["heaven"]
    rng = random.Random(2)
    worst = sorted(env["full"], key=h)[-len(env["full"]) // 4:]
    at = m.drift(env["train_csv"], rng.sample(env["test"], 100) + rng.sample(worst, 100))
    assert at is not None and 100 <= at < 200, f"warned at {at}"


# ---------------------------------------------------------------- blame

def test_blame_names_inputs_that_really_matter(env):
    """'Which passes are to blame?' The named columns must be real inputs, and they must
    move quality more than an average input does."""
    m, h, test = step(env["domain"], "blame"), env["heaven"], env["test"]
    cols = c.inputs(env["header"])
    out = list(m.blame(env["train_csv"]))
    named = [x for x in out if x in cols][:3]
    assert named, f"no real input named in {out[:5]}"
    eff = {x: effect(test, x, h) for x in cols}
    assert statistics.mean(eff[x] for x in named) > statistics.mean(eff.values())


def effect(rows, col, h):
    """How far mean distance-to-heaven moves across an input's values. Numeric inputs with
    many values (income, age) are cut into quartiles first; otherwise no value repeats often
    enough to measure and every continuous input would score 0."""
    xs = [r[col] for r in rows]
    if all(isinstance(x, float) for x in xs) and len(set(xs)) > 10:
        qs = statistics.quantiles(xs, n=4)
        key = lambda x: sum(x > q for q in qs)
    else:
        key = lambda x: x
    by = {}
    for r in rows:
        by.setdefault(key(r[col]), []).append(h(r))
    ms = [statistics.mean(v) for v in by.values() if len(v) >= 5]
    return max(ms) - min(ms) if len(ms) > 1 else 0


# ---------------------------------------------------------------- justify

def test_justify_gives_checkable_reasons(env):
    """'Explain it to someone who distrusts magic.' The explanation names real columns,
    and a good row and a bad row get different reasons."""
    m, h, test = step(env["domain"], "justify"), env["heaven"], env["test"]
    cols = c.inputs(env["header"]) + c.goals(env["header"])
    text = m.explain(env["train_csv"])
    assert len(text.split()) >= 10 and any(x in text for x in cols)
    good, bad = min(test, key=h), max(test, key=h)
    a, b = m.why(env["train_csv"], good), m.why(env["train_csv"], bad)
    assert a.strip() and b.strip() and a != b


# ---------------------------------------------------------------- choose

def test_choose_finds_a_top_quarter_row_within_budget(env):
    """'Find me the best while measuring only 30.' Like finding a good house after only a
    few viewings: the pick must be in the best quarter of the file, and the 31st label
    must never be asked for."""
    m, h, train = step(env["domain"], "choose"), env["heaven"], env["train"]
    gs = c.goals(env["header"])
    cut = sorted(h(r) for r in train)[len(train) // 4]
    for _ in range(3):
        calls = [0]

        def label(i):
            calls[0] += 1
            if calls[0] > 30:
                raise c.Budget("more than 30 labels")
            return {g: train[i][g] for g in gs}

        pick = m.choose(env["blind_csv"], label, 30)
        assert 0 <= pick < len(train)
        assert h(train[pick]) <= cut, f"pick d2h {h(train[pick]):.2f}, top quarter <= {cut:.2f}"


def test_choose_one_goal_optimises_that_goal(env):
    """'If I only care about speed, does the best choice change?' With goal= set, the pick
    must be in the best quarter on that goal."""
    m, train = step(env["domain"], "choose"), env["train"]
    g, gs = MAIN[env["domain"]], c.goals(env["header"])
    vals = sorted((r[g] for r in train), reverse=g.endswith("+"))
    cut = vals[len(vals) // 4]
    pick = m.choose(env["blind_csv"], lambda i: {k: train[i][k] for k in gs}, 30, goal=g)
    assert not better(g, cut, train[pick][g]), f"{g}={train[pick][g]}, top quarter {cut}"


# ---------------------------------------------------------------- fix

def test_fix_respects_frozen_and_changes_little(env):
    """'We can't touch inline; what's the best fix without it?' The frozen column keeps its
    value, something does change, and most inputs stay as they were."""
    m, h, gs = step(env["domain"], "fix"), env["heaven"], c.goals(env["header"])
    cols, frozen = c.inputs(env["header"]), FROZEN[env["domain"]]
    row = max(env["test"], key=h)
    new = m.fix(env["train_csv"], c.without(row, gs), (frozen,))
    assert c.cell(str(new[frozen])) == row[frozen]
    changed = [x for x in cols if x in new and c.cell(str(new[x])) != row[x]]
    assert 0 < len(changed) <= len(cols) / 2, f"changed {len(changed)} of {len(cols)}"


def test_fix_makes_bad_rows_better(env):
    """'This build is slow: what should I flip?' After the fix, the 10 worst rows must be
    better on average than before (judged as the harness's fix scorer judges them)."""
    m = step(env["domain"], "fix")
    out = c.score_fix(m, env)
    assert out["ok"], out["extra"]
    assert out["score"] < out["baseline"], (out["score"], out["baseline"])


# ---------------------------------------------------------------- spot

def test_spot_flags_an_impossible_record(env):
    """'Flag records that look wrong: impossible ages, odd incomes.' A copy of an ordinary
    row with one input set far outside anything seen must look more suspicious than every
    ordinary row."""
    m, test = step(env["domain"], "spot"), env["test"]
    col = FROZEN[env["domain"]] if env["domain"] != "ssw" else MAIN["ssw"]
    lo = min(r[col] for r in env["full"])
    hi = max(r[col] for r in env["full"])
    odd = dict(test[0])
    odd[col] = hi + 10 * (hi - lo)          # an age of ~200; a build 10x slower than any
    rows = test[1:51] + [odd]
    s = list(m.odd(env["train_csv"], rows))
    assert len(s) == len(rows)
    assert s[-1] > max(s[:-1]), f"impossible row scored {s[-1]}, max ordinary {max(s[:-1])}"


def test_spot_catches_planted_glitches(env):
    """'Flag any result that looks like a glitch.' Of 10 planted in-range glitches among
    200 rows, at least 3 must be in its top 10 (random would catch 0.5)."""
    out = c.score_spot(step(env["domain"], "spot"), env)
    assert out["ok"] and out["score"] >= 0.3, out["score"]


# ---------------------------------------------------------------- race

def test_race_reports_ours_against_a_rival(env):
    """'Race our tuner against a random search and a standard tool.' A score for ours and
    at least one rival, all real numbers."""
    out = step(env["domain"], "race").race(env["train_csv"], env["test_csv"])
    assert "ours" in out and len(out) >= 2
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in out.values())
