# Pre-registered claim

**Status: final, 2026-11-15, committed at tag `step0`, before any skill code existed. This
text is never edited. Any later change goes in the dated "Amendments" section below, with
the reason.**

## The two hypotheses (verbatim from the project spec)

> **The Timm hypothesis.** Neuro-symbolic systems improve when their symbolic half is
> factored into small reusable structures. The ten skills are synonyms: one machine
> (cluster, tree, leaf) wearing ten hats. Hence an LLM, or a human, extends a well-factored
> library with less new code, and fewer errors, than a monolithic one.

> **The rival.** The ten skills are ten separate problems. Factoring buys nothing: skill i+1
> costs about the same whoever writes it, and whatever library sits underneath.

## Domains and data

Three clients on three MOOT data sets, one shared codebase, used exactly as MOOT ships them:
a compiler performance engineer tuning 16 LLVM passes (`config/SS-W.csv`, 65,536 rows,
2 goals); a football scout looking for strong penalty-takers (`behavior_data/all_players.csv`,
17,737 rows, 2 goals); and a retail marketing manager targeting campaigns
(`sales_data/Marketing_Analytics.csv`, 2,205 rows, 8 goals). Ten skills per domain, one
git-tagged step per skill: steps 1–10 SS-W, 11–20 players, 21–30 marketing. The first domain
builds the library, and domains 2 and 3 test whether it transfers.

## Measures

- **New code per step:** non-blank, non-comment Python lines added under `src/` and
  `domains/` between consecutive tags (`harness/loc.py`); for the LLM treatments, lines in
  the code the LLM returns for that step.
- **Correctness per step:** whether the step's tests pass, plus the skill's own score where
  it has one (e.g. prediction error for *guess*, distance-to-heaven of the pick for *choose*).
- **Comparisons:** only differences that `same` (Cliff's delta + Kolmogorov-Smirnov,
  from ezr) certifies are reported; everything else is called a tie.
- **Treatments:** the seven in the spec; N ≥ 10 fresh, memory-free trials per LLM treatment.

## Win conditions

**The Timm hypothesis wins if all three hold:**

1. **Bars fall.** In each domain, new code in its last five steps is smaller than in its
   first five, and `same` says the difference is real (treatment 7 and reuse treatments 2, 4, 6).
2. **Reuse beats no-reuse.** For each library (plain Python, scikit-learn, ezr), the
   reuse treatment writes less new code per step than its no-reuse twin (2 < 1, 4 < 3,
   6 < 5), certified by `same`, **without** being worse on correctness.
3. **Transfer.** Domains 2 and 3 each need less than half the new code that domain 1
   needed (treatment 7).

**The rival wins if:** new code per step is a `same`-certified tie between the first and
last halves of each domain, **and** each reuse treatment ties with its no-reuse twin.

**Anything else is a split verdict.** We report which conditions held, per domain and
overall, and do not round it up to a win for either side.

## Amendments

**2026-11-22: N per LLM treatment is 3–5, not ≥ 10.** The course instructor ruled that 3–5
repeats per LLM treatment is enough, to keep runtime and token use within the course
budget. We ran T1, T2, T5 and T6 five times over all 30 steps, and T3 and T4 four times
over all 30 steps. Smaller N makes `same` less likely to certify a difference, so it biases
the comparisons toward ties, not toward either hypothesis. Analysis: `harness/claims.py`.

**2026-11-22: each data set is a seeded 1000-row sample, split 80/20.** The instructor
allowed capping each data set at 1000 randomly picked rows so that runs take minutes.
`harness/data.py` draws 1000 rows per domain (seed 1234567891) from the MOOT csv as
shipped, copies them byte for byte, and cuts them 800/200 into train and test. Every
treatment gets the same split. The files are sampled, not edited. Row counts above
describe the full files, not what the skills saw.

**2026-11-22: how "without being worse on correctness" is tested.** The claim did not say
how to test this, and we chose the method after seeing results. We compare two per-step
0/1 outcomes, the same unit as new code: the code ran (`ran_ok`), and, for steps with a
score, it beat the step's baseline. A reuse treatment counts as worse only if `same`
certifies a lower rate. We first tried per-trial rates, but with 3–5 heavily tied values
a single failure in 50 steps pushed Cliff's delta past 0.197, so we dropped that version.

**2026-11-28: the `fix` scorer is replaced, after seeing results.** The first scorer judged a
repaired row by the goals of the single row in the full file with the fewest mismatched
cells. On players (55 inputs) and marketing, whose inputs are mostly continuous, that row
is almost always the original bad row: 35 of the 41 scored repairs there scored exactly
their baseline (0.86), so the score could barely move. Some sklearn trials also returned
changed values as text (`"0"`), which matched no row, so their recorded scores were
arbitrary (T3 r3 and T4 r1 on the compiler domain; T3 r3 also on players and marketing). The new scorer (`harness/contracts.py`, `score_fix`): (1) reads values the way
the harness reads a csv cell, so `"0"` is 0.0; (2) if the repaired inputs match a measured
row, uses that row's goals, as before; (3) otherwise estimates the goals as the mean of the
5 nearest rows of the full file in range-normalised input space, leaving the original row
out, and estimates the unrepaired row the same way for the baseline, so a do-nothing repair
gains nothing. Every compiler-domain row has an exact match (the file holds all 2^16 flag
settings), so step (3) only matters for players and marketing. All 78 `fix` steps were
re-scored from their saved code (`harness/rescore_fix.py` → `results/fix_rescore.csv`; no
LLM calls); `results/results.csv` is unchanged. The old method, recomputed beside the new
one, reproduces every recorded score (64 of 64; the other 14 steps have no recorded score
because they crashed or timed out). Steps that crashed or timed out originally still do.
Effect: players and marketing medians now range 0.74–0.86 against baselines of 0.77–0.80
(most repairs help little; T4 on marketing is worse than no repair); the two compiler
trials move from 0.33/0.34 to 0.26/0.26. Conditions 1 and 2 are unchanged (0/9 and 10/12
cells). On external quality all six treatments still tie overall.
