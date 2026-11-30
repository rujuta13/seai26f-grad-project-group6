"""Charts for the report and slides, from results/*.csv.   python3 harness/make_figs.py

Writes report/figs/*.png (16:9-friendly, 200 dpi) and results/tables.md. No LLM calls.
Colour = library (Python blue, sklearn orange, ezr aqua); reuse = solid, no-reuse = light
tint + hatch, so the twins never differ by colour alone. Every mark carries a value label.
"""
import csv
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt               # noqa: E402
from matplotlib.patches import Patch          # noqa: E402
from matplotlib.lines import Line2D           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "harness"))
import claims                                  # noqa: E402

OUT = os.path.join(ROOT, "report", "figs")
os.makedirs(OUT, exist_ok=True)

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
HUE = {"python": "#2a78d6", "sklearn": "#eb6834", "ezr": "#1baf7a"}
LIB = {"1": "python", "2": "python", "3": "sklearn", "4": "sklearn", "5": "ezr", "6": "ezr"}
REUSE = {"1": False, "2": True, "3": False, "4": True, "5": False, "6": True}
NAME = {"1": "T1 Python", "2": "T2 Python + reuse", "3": "T3 sklearn",
        "4": "T4 sklearn + reuse", "5": "T5 ezr", "6": "T6 ezr + reuse"}
DOM = ["ssw", "players", "marketing"]
DLABEL = {"ssw": "SS-W (domain 1)", "players": "Players (domain 2)",
          "marketing": "Marketing (domain 3)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 34, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 12,
})


def tint(hex_, k=0.55):
    """Mix a hue toward white: the no-reuse twin's fill."""
    h = hex_.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(c + (255 - c) * k):02x}" for c in rgb)


def style(t):
    """(facecolor, hatch, edgecolor) for a treatment's bars."""
    c = HUE[LIB[t]]
    return (c, None, c) if REUSE[t] else (tint(c), "///", c)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=12, va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("wrote", os.path.relpath(os.path.join(OUT, name), ROOT))


ALL = claims.rows()
R = [r for r in ALL if r["treatment"] != "7"]        # T1-T6, the LLM runs
T7 = [r for r in ALL if r["treatment"] == "7"]       # hand-written, one run (results/t7.csv)
T7C = "#3d3d3a"                                      # T7's colour: near-black, no library hue
T7DOM = [d for d in ["ssw", "players", "marketing"]
         if sum(r["domain"] == d for r in T7) == 10]   # domains T7 has finished


def reps(t):
    return len({r["repeat"] for r in R if r["treatment"] == t})


def trials(t, d):
    """Complete 10-step trials of treatment t in domain d: {repeat: [rows]}."""
    tr = defaultdict(list)
    for r in R:
        if r["treatment"] == t and r["domain"] == d:
            tr[r["repeat"]].append(r)
    return {k: v for k, v in tr.items() if len(v) == 10}


def per_trial(t, d, f):
    return [f(v) for v in trials(t, d).values()]


def treatment_legend(ax, ts, extra=(), **kw):
    hs = []
    for t in ts:
        fc, h, ec = style(t)
        hs.append(Patch(facecolor=fc, hatch=h, edgecolor=ec, label=NAME[t]))
    ax.legend(handles=hs + list(extra), **kw)


# ------------------------------------------------------------ 1. new code per domain
def fig_loc_by_domain():
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ts = list("123456")
    w = 0.115
    for i, d in enumerate(DOM):
        x7 = i + (len(ts) - 3) * (w + 0.012)
        mine = [int(r["new_loc"]) for r in T7 if r["domain"] == d]
        if len(mine) == 10:
            ax.bar(x7, sum(mine), w, color=T7C, edgecolor=T7C, linewidth=1)
            ax.text(x7, sum(mine) + 25, f"{sum(mine)}", ha="center", va="bottom", fontsize=10,
                    color=INK)
        elif T7:
            ax.text(x7, 25, "T7: not\nyet", ha="center", va="bottom", fontsize=9,
                    color=MUTED, rotation=90)
        for j, t in enumerate(ts):
            vals = per_trial(t, d, lambda v: sum(int(x["new_loc"]) for x in v))
            x = i + (j - 3) * (w + 0.012)
            if not vals:
                ax.text(x, 25, "no data\nyet", ha="center", va="bottom", fontsize=9,
                        color=MUTED, rotation=90)
                continue
            fc, h, ec = style(t)
            med = st.median(vals)
            ax.bar(x, med, w, color=fc, hatch=h, edgecolor=ec, linewidth=1)
            ax.plot([x, x], [min(vals), max(vals)], color=INK2, lw=1.2)
            ax.text(x, max(vals) + 25, f"{med:.0f}", ha="center", va="bottom", fontsize=10,
                    color=INK)
    ax.set_xticks(range(3), [DLABEL[d] for d in DOM])
    ax.set_ylabel("new lines of code per 10-step domain")
    ax.grid(axis="x", visible=False)
    ax.set_title("Reuse treatments write far less new code once they leave domain 1")
    n = {t: reps(t) for t in ts}
    subtitle(ax, "median over repeats (bar), min–max (line). "
                 + "; ".join(f"{', '.join('T' + t for t in ts if n[t] == k)}: {k} repeats"
                             for k in sorted(set(n.values()), reverse=True))
                 + ("; T7: 1 run, by hand" if T7 else ""))
    treatment_legend(ax, ts, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=11,
                     extra=[Patch(facecolor=T7C, label="T7 by hand")] if T7 else [])
    ax.set_ylim(0, 1900)
    save(fig, "01_new_code_by_domain.png")


# ------------------------------------------------------------ 2. new code per step, 1-30
def fig_loc_per_step():
    fig, ax = plt.subplots(figsize=(14, 6.5))
    for k, d in enumerate(DOM):
        if k % 2:
            ax.axvspan(10 * k + 0.5, 10 * k + 10.5, color="#f3f2ee", zorder=0, lw=0)
        ax.text(10 * k + 5.5, 0.97, DLABEL[d], transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=INK2, fontsize=12, fontweight="bold")
    ends = []
    for t in ("1", "2", "5", "6"):
        c = HUE[LIB[t]]
        ys = []
        for n in range(1, 31):
            v = [int(r["new_loc"]) for r in R if r["treatment"] == t and int(r["step"]) == n]
            ys.append(st.mean(v))
        ls = "-" if REUSE[t] else (0, (5, 3))
        for k in range(3):  # break the line at domain boundaries
            xs = list(range(10 * k + 1, 10 * k + 11))
            ax.plot(xs, ys[10 * k:10 * k + 10], color=c if REUSE[t] else tint(c, 0.2),
                    lw=2.4 if REUSE[t] else 2, ls=ls, solid_capstyle="round",
                    marker="o" if REUSE[t] else None, ms=5, mec=SURF, mew=1.5)
        ends.append([ys[-1], NAME[t]])
    if T7:
        for k in range(3):
            got = {int(r["step"]): int(r["new_loc"]) for r in T7
                   if 10 * k < int(r["step"]) <= 10 * k + 10}
            if len(got) == 10:
                xs = sorted(got)
                ax.plot(xs, [got[x] for x in xs], color=T7C, lw=2.4, marker="s", ms=5,
                        mec=SURF, mew=1.5, zorder=4)
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 9 lines apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 9)
    for y, lab in ends:
        ax.text(30.4, y, lab, color=INK, fontsize=11, va="center")
    ax.set_xlim(0.5, 34.5)
    ax.set_ylim(0, 260)
    ax.set_xticks([1, 5, 10, 11, 15, 20, 21, 25, 30])
    ax.set_xlabel("step  (each domain: remember, guess, certify, flow, blame | "
                  "justify, choose, fix, spot, race)")
    ax.set_ylabel("mean new lines of code in the step")
    ax.set_title("Code drops at each new domain, then climbs again within it")
    subtitle(ax, "mean over 5 repeats; solid = reuse, dashed = no reuse"
                 + ("; black squares = T7 by hand (one run)" if T7 else ""))
    handles = [Line2D([], [], color=HUE["python"], lw=2.4, marker="o", label="T2 Python + reuse"),
               Line2D([], [], color=tint(HUE["python"], .2), lw=2, ls=(0, (5, 3)), label="T1 Python"),
               Line2D([], [], color=HUE["ezr"], lw=2.4, marker="o", label="T6 ezr + reuse"),
               Line2D([], [], color=tint(HUE["ezr"], .2), lw=2, ls=(0, (5, 3)), label="T5 ezr")]
    if T7:
        handles.append(Line2D([], [], color=T7C, lw=2.4, marker="s", label="T7 by hand"))
    ax.legend(handles=handles, loc="upper center", ncol=len(handles),
              bbox_to_anchor=(0.45, -0.13))
    save(fig, "02_new_code_per_step.png")


# ------------------------------------------------------------ dumbbells for conditions 1, 2
def dumbbell(rows_, title, sub, left_lab, right_lab, name, xlabel):
    """rows_: (label, hue, left, right, verdict, good) top to bottom."""
    fig, ax = plt.subplots(figsize=(13, 0.62 * len(rows_) + 1.8))
    for i, (lab, c, a, b, v, good) in enumerate(rows_):
        y = len(rows_) - 1 - i
        ax.plot([a, b], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([a], [y], s=120, facecolor=SURF, edgecolor=c, lw=2.2, zorder=3)
        ax.scatter([b], [y], s=120, facecolor=c, edgecolor=SURF, lw=2, zorder=3)
        lo, hi = sorted([a, b])
        ax.text(lo - 2.5, y, f"{lo:.0f}", ha="right", va="center", fontsize=10, color=INK2)
        ax.text(hi + 2.5, y, f"{hi:.0f}", ha="left", va="center", fontsize=10, color=INK2)
        mark = {"less": "✓ certified lower", "more": "✗ certified higher", "tie": "= tie"}[v]
        ax.text(1.02, y, mark, transform=ax.get_yaxis_transform(), va="center", fontsize=12,
                color=INK if good else INK2, fontweight="bold" if good else "normal")
    ax.set_yticks(range(len(rows_)), [r[0] for r in rows_][::-1])
    ax.set_ylim(-0.7, len(rows_) - 0.3)
    ax.set_xlim(0, max(max(r[2], r[3]) for r in rows_) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    subtitle(ax, sub)
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=10, mfc=SURF, mec=INK2, mew=2, label=left_lab),
        Line2D([], [], ls="", marker="o", ms=10, mfc=INK2, mec=SURF, label=right_lab)],
        loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.11 * 7 / len(rows_)))
    save(fig, name)


def fig_cond2():
    rows_ = []
    for lib, (a, b) in claims.TWINS.items():
        for d in DOM:
            steps = claims.DOMAINS[d]
            la, lb = claims.loc(R, a, steps), claims.loc(R, b, steps)
            if not la:
                continue
            v = claims.verdict(lb, la)
            rows_.append((f"{lib}  ·  {d}", HUE[lib], st.mean(la), st.mean(lb), v, v == "less"))
    held = sum(r[-1] for r in rows_)
    dumbbell(rows_, f"Condition 2 holds: reuse writes certified less code in {held} of {len(rows_)} cells",
             "mean new lines per step, no-reuse twin vs reuse twin; certified by ezr `same` "
             "(Cliff's δ + KS). Correctness tied in every cell.",
             "no reuse (T1/T3/T5)", "reuse (T2/T4/T6)", "03_condition2_reuse.png",
             "mean new lines of code per step")


def fig_cond1():
    rows_ = []
    for t in ("2", "4", "6"):
        for d in DOM:
            steps = claims.DOMAINS[d]
            f, l_ = claims.loc(R, t, steps[:5]), claims.loc(R, t, steps[5:])
            if not f:
                continue
            v = claims.verdict(l_, f)
            rows_.append((f"{NAME[t]}  ·  {d}", HUE[LIB[t]], st.mean(f), st.mean(l_), v,
                          v == "less"))
    for d in DOM:
        steps = claims.DOMAINS[d]
        f, l_ = claims.loc(T7, "7", steps[:5]), claims.loc(T7, "7", steps[5:])
        if f and l_:
            v = claims.verdict(l_, f)
            rows_.append((f"T7 by hand  ·  {d}", T7C, st.mean(f), st.mean(l_), v, v == "less"))
    dumbbell(rows_, "Condition 1 fails: within a domain, later steps need MORE code",
             "mean new lines per step, first five steps vs last five, per domain; "
             "steps 6–10 are bigger skills (justify, choose, fix, spot, race)"
             + ("; T7 is one run, so `same` compares its five steps" if T7 else ""),
             "first five steps", "last five steps", "04_condition1_bars.png",
             "mean new lines of code per step")


# ------------------------------------------------------------ 5. competency by skill
def fig_skills():
    by, fails, tot = defaultdict(list), defaultdict(int), defaultdict(int)
    for r in R:
        tot[r["skill"]] += 1
        fails[r["skill"]] += r["ran_ok"] != "True"
        b = claims.beats(r)
        if b is not None:
            by[r["skill"]].append(b)
    skills = sorted(tot, key=lambda s: (sum(by[s]) / len(by[s])) if by[s] else 2)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i, s in enumerate(skills):
        if by[s]:
            p = 100 * sum(by[s]) / len(by[s])
            ax.barh(i, p, 0.55, color=HUE["python"])
            ax.text(p + 1, i, f"{p:.0f}%  ({sum(by[s])}/{len(by[s])})", va="center",
                    fontsize=11, color=INK)
        else:
            ax.text(1, i, "no single score (judged by contract only)", va="center",
                    fontsize=11, color=MUTED)
        ax.text(1.02, i, f"{fails[s]} / {tot[s]}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=11, color=INK if fails[s] else MUTED)
    ax.set_ylim(-0.6, len(skills) + 0.2)
    ax.text(1.02, len(skills) - 0.25, "failed to run", transform=ax.get_yaxis_transform(),
            fontsize=11, color=INK2, fontweight="bold")
    ax.set_yticks(range(len(skills)), skills)
    ax.set_xlim(0, 115)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("steps that beat the skill's naive baseline on the shared test split")
    low = [s for s in skills if by[s]][:2]          # sorted weakest first
    ax.set_title(f"Competency: Haiku is strong on easy skills, weakest on {low[0]} and {low[1]}")
    subtitle(ax, f"all treatments, all repeats ({len(R)} steps). "
                 f"{sum(fails.values())} steps failed to run or broke the contract")
    save(fig, "05_competency_by_skill.png")


# ------------------------------------------------------------ 6/7. runtime and tokens
def fig_cost(metric, fname, title, ylabel, fmt, sub):
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ts = list("123456")
    w = 0.13
    top = 0
    for i, d in enumerate(DOM):
        for j, t in enumerate(ts):
            vals = per_trial(t, d, metric)
            x = i + (j - 2.5) * (w + 0.012)
            if not vals:
                ax.text(x, 0.3, "no data yet", ha="center", va="bottom", fontsize=9,
                        color=MUTED, rotation=90)
                continue
            fc, h, ec = style(t)
            med = st.median(vals)
            top = max(top, med)
            ax.bar(x, med, w, color=fc, hatch=h, edgecolor=ec, linewidth=1)
            ax.text(x, med * 1.01, fmt(med), ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(3), [DLABEL[d] for d in DOM])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, top * 1.3)
    ax.set_title(title)
    subtitle(ax, sub)
    treatment_legend(ax, ts, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=11)
    save(fig, fname)


# ------------------------------------------------------------ 8. the flow failure
def fig_flow():
    def load(p):
        with open(p, newline="") as f:
            rows_ = list(csv.reader(f))
        h = rows_[0]
        a, b = h.index("Penalties+"), h.index("Strength+")
        return [(float(r[a]), float(r[b])) for r in rows_[1:]]
    tr = load(os.path.join(ROOT, "data", "splits", "players-train.csv"))
    te = load(os.path.join(ROOT, "data", "splits", "players-test.csv"))
    front = [p for p in tr if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in tr)]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.scatter(*zip(*tr), s=14, color="#c9c8c2", lw=0, label=f"training players ({len(tr)})")
    ax.scatter(*zip(*te), s=26, facecolor="none", edgecolor=HUE["python"], lw=1.2,
               label=f"new (test) players ({len(te)}): 0 kept")
    fr = sorted(set(front))
    ax.plot(*zip(*fr), color=HUE["sklearn"], lw=2, drawstyle="steps-post", zorder=2)
    ax.scatter(*zip(*fr), s=90, color=HUE["sklearn"], edgecolor=SURF, lw=2, zorder=3,
               label=f"Pareto front of training ({len(fr)} points)")
    ax.set_xlabel("Penalties (higher is better)")
    ax.set_ylabel("Strength (higher is better)")
    ax.set_title("Why players step 14 failed: a domain-1 rule that keeps nothing in domain 2")
    def failed(ts):
        runs = [r for r in R if r["domain"] == "players" and r["skill"] == "flow"
                and r["treatment"] in ts]
        bad = sum(r["ran_ok"] != "True" or '"kept": 0' in r["extra"] for r in runs)
        return f"{bad}/{len(runs)}"
    subtitle(ax, "keep a player only if nobody seen so far beats them on both goals: with 2 goals, "
                 f"no new player passes (Python {failed('12')} runs fail, sklearn {failed('34')})")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    save(fig, "08_flow_failure_players.png")


# ------------------------------------------------------------ 9. failures heatmap
def fig_failures():
    skills = ["remember", "guess", "certify", "flow", "blame", "justify", "choose", "fix",
              "spot", "race"]
    ts = list("123456")
    grid = [[sum(1 for r in R if r["treatment"] == t and r["skill"] == s
                 and r["ran_ok"] != "True") for s in skills] for t in ts]
    n = [[sum(1 for r in R if r["treatment"] == t and r["skill"] == s) for s in skills]
         for t in ts]
    ramp = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    for i, t in enumerate(ts):
        for j, s in enumerate(skills):
            v = grid[i][j]
            c = ramp[min(v, len(ramp) - 1)]
            ax.add_patch(plt.Rectangle((j + .04, i + .06), .92, .88, color=c, lw=0))
            ax.text(j + .5, i + .5, f"{v}" if n[i][j] else "–", ha="center", va="center",
                    fontsize=13, color="#fcfcfb" if v >= 4 else (INK if v else MUTED),
                    fontweight="bold" if v else "normal")
    ax.set_xlim(0, len(skills))
    ax.set_ylim(len(ts), 0)
    ax.set_xticks([j + .5 for j in range(len(skills))], skills)
    ax.set_yticks([i + .5 for i in range(len(ts))],
                  [f"{NAME[t]}  ({len({r['repeat'] for r in R if r['treatment'] == t})} reps × "
                   f"{sum(n[i]) // len({r['repeat'] for r in R if r['treatment'] == t})} steps)"
                   for i, t in enumerate(ts)])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Where the code failed: fix (mostly ezr) and players flow (Python and sklearn)")
    subtitle(ax, "steps that crashed, timed out or broke the contract, per treatment and "
                 "skill (all domains and repeats)")
    save(fig, "09_failures_heatmap.png")


def fig_external():
    """Rank per skill on its external metric (harness/external.py), 1 = best."""
    import external
    ranks = external.report(external.rows(), quiet=True)
    skills = list(external.METRICS)
    ts = list("123456")
    shade = {1: "#184f95", 2: "#6da7ec", 3: "#cde2fb", 4: "#e8f1fd", 5: "#f4f8fe"}
    fig, ax = plt.subplots(figsize=(13, 6.2 if external.T7_STANDING else 5.2))
    for i, t in enumerate(ts):
        for j, s in enumerate(skills + ["firsts"]):
            if s == "firsts":
                v = sum(ranks[k].get(t) == 1 for k in skills if k not in external.CEILING)
                ax.text(j + .5, i + .5, f"{v} / {len(skills) - len(external.CEILING)}",
                        ha="center", va="center", fontsize=14, color=INK, fontweight="bold")
                continue
            r = ranks[s].get(t)
            ceil = s in external.CEILING
            c = SURF if ceil or r is None else shade[min(r, 5)]
            ax.add_patch(plt.Rectangle((j + .04, i + .06), .92, .88, facecolor=c,
                                       hatch="///" if ceil else None,
                                       edgecolor=GRID if ceil else c, lw=0))
            ax.text(j + .5, i + .5, "–" if r is None else str(r), ha="center", va="center",
                    fontsize=14, color="#fcfcfb" if r == 1 and not ceil else
                    (MUTED if ceil else INK), fontweight="bold" if r == 1 else "normal")
    t7 = external.T7_STANDING                # filled by report(): share of LLM trials T7 beats
    rows_y = len(ts)
    if t7:                                   # T7: one run, so a standing, not a rank
        y = len(ts) + .25
        ax.axhline(y, color=GRID, lw=1.5)
        for j, s in enumerate(skills):
            v = st.mean(t7[s]) if s in t7 else None
            ceil = s in external.CEILING
            ax.add_patch(plt.Rectangle((j + .04, y + .06), .92, .88, facecolor=SURF,
                                       hatch="///" if ceil else None,
                                       edgecolor=GRID if ceil else T7C, lw=0 if ceil else 1.2))
            ax.text(j + .5, y + .5, "–" if v is None else f"{round(100 * v)}%", ha="center",
                    va="center", fontsize=13, color=MUTED if ceil else INK)
        ax.text(len(skills) + .5, y + .5, "beats\n% of LLM", ha="center", va="center",
                fontsize=10, color=INK2)
        rows_y = len(ts) + 1.25
    ax.axvline(len(skills) + .02, color=GRID, lw=1.5)
    ax.set_xlim(0, len(skills) + 1)
    ax.set_ylim(rows_y, 0)
    ax.set_xticks([j + .5 for j in range(len(skills) + 1)],
                  [f"{s}\n(ceiling)" if s in external.CEILING else
                   f"{s}\n" + external.METRICS[s][0][0].replace(" ", "\n") for s in skills]
                  + ["rank-1\ncount"],
                  fontsize=11)
    ax.set_yticks([i + .5 for i in range(len(ts))] + ([len(ts) + .75] if t7 else []),
                  [NAME[t] for t in ts] + ([f"T7 by hand\n(1 run, {len(T7DOM)} domain"
                                            f"{'s' if len(T7DOM) > 1 else ''})"] if t7 else []))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("What the client gets: no treatment is best at everything")
    subtitle(ax, "rank on each skill's external metric, ezr `same` over 3 domains × repeats "
                 "(1 = best; ties share a rank). Overall, all six tie.")
    save(fig, "10_external_ranks.png")


# ------------------------------------------------------------ tables
def tables():
    L = ["# Tables for the slides", "", "Generated by `python3 harness/make_figs.py` from "
         "`results/results.csv`. Repeat 0 (smoke tests) excluded.", ""]
    L += ["## Per treatment and domain (median per 10-step trial)", "",
          "| Treatment | Domain | Repeats | New LOC (median) | LOC range | Model minutes | "
          "Output tokens | Code ran | Beats baseline |", "|---|---|---|---|---|---|---|---|---|"]
    for t in "123456":
        for d in DOM:
            tr = trials(t, d)
            if not tr:
                L.append(f"| {NAME[t]} | {d} | 0 | – | – | – | – | – | – |")
                continue
            vs = list(tr.values())
            loc = [sum(int(x["new_loc"]) for x in v) for v in vs]
            mins = [sum(float(x["seconds"]) for x in v) / 60 for v in vs]
            outt = [sum(int(x["output_tokens"] or 0) for x in v) for v in vs]
            ok = sum(x["ran_ok"] == "True" for v in vs for x in v)
            bb = [claims.beats(x) for v in vs for x in v if claims.beats(x) is not None]
            L.append(f"| {NAME[t]} | {d} | {len(vs)} | {st.median(loc):.0f} | "
                     f"{min(loc)}–{max(loc)} | {st.median(mins):.1f} | "
                     f"{st.median(outt) / 1000:.0f}k | {ok}/{10 * len(vs)} | "
                     f"{sum(bb)}/{len(bb)} ({100 * sum(bb) / len(bb):.0f}%) |")
    L += ["", "## Condition 2: reuse vs no-reuse (mean new LOC per step)", "",
          "| Library | Domain | No reuse | Reuse | Change | `same` verdict | Correctness |",
          "|---|---|---|---|---|---|---|"]
    for lib, (a, b) in claims.TWINS.items():
        for d in DOM + ["overall"]:
            steps = claims.DOMAINS.get(d, range(1, 31))
            la, lb = claims.loc(R, a, steps), claims.loc(R, b, steps)
            if not la:
                continue
            v = claims.verdict(lb, la)
            oka = claims.per_step(R, a, steps, lambda r: r["ran_ok"] == "True")
            okb = claims.per_step(R, b, steps, lambda r: r["ran_ok"] == "True")
            cv = claims.verdict(okb, oka)
            L.append(f"| {lib} | {d} | {st.mean(la):.0f} | {st.mean(lb):.0f} | "
                     f"{100 * (st.mean(lb) / st.mean(la) - 1):+.0f}% | "
                     f"{'certified lower' if v == 'less' else v} | "
                     f"{'tied' if cv == 'tie' else cv} ({st.mean(oka):.0%} vs {st.mean(okb):.0%} ran) |")
    L += ["", "## Condition 1: first five vs last five steps (mean new LOC per step)", "",
          "| Treatment | Domain | First 5 | Last 5 | `same` verdict |", "|---|---|---|---|---|"]
    for t in ("2", "4", "6"):
        for d in DOM:
            steps = claims.DOMAINS[d]
            f, l_ = claims.loc(R, t, steps[:5]), claims.loc(R, t, steps[5:])
            if not f:
                continue
            v = claims.verdict(l_, f)
            L.append(f"| {NAME[t]} | {d} | {st.mean(f):.0f} | {st.mean(l_):.0f} | "
                     f"{ {'less': 'falls (holds)', 'more': 'rises (certified)', 'tie': 'tie'}[v]} |")
    for d in DOM:
        steps = claims.DOMAINS[d]
        f, l_ = claims.loc(T7, "7", steps[:5]), claims.loc(T7, "7", steps[5:])
        if f and l_:
            v = claims.verdict(l_, f)
            L.append(f"| T7 by hand (1 run) | {d} | {st.mean(f):.0f} | {st.mean(l_):.0f} | "
                     f"{ {'less': 'falls (holds)', 'more': 'rises (certified)', 'tie': 'tie'}[v]} |")
    L += ["", "## Verdict", "", "| Condition | Result | Notes |", "|---|---|---|",
          "| 1. Bars fall | **Fails** | rises in 6 of 11 cells, tie in 5 (incl. T7 SS-W and players); skill-size confound |",
          "| 2. Reuse beats no-reuse | **Holds 11 of 12 cells** | 8 of 9 domain cells, 3 of 3 "
          "overall; miss: Python SS-W (tie) |",
          "| 3. Transfer | **Holds for players** | T7 players: 10 lines, 3% of SS-W's 381 (certified less); marketing pending |",
          "| Overall | **Split verdict** | as pre-registered: neither side wins outright |"]
    p = os.path.join(ROOT, "results", "tables.md")
    with open(p, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote results/tables.md")


if __name__ == "__main__":
    fig_loc_by_domain()
    fig_loc_per_step()
    fig_cond2()
    fig_cond1()
    fig_skills()
    fig_cost(lambda v: sum(float(x["seconds"]) for x in v) / 60, "06_runtime.png",
             "Runtime: a whole 10-step domain takes minutes, not hours",
             "model minutes per 10-step domain (median)", lambda m: f"{m:.1f}",
             "model-call time only, scoring excluded. T4 is inflated by a few rate-limited "
             "calls on the second machine")
    fig_cost(lambda v: sum(int(x["output_tokens"] or 0) for x in v) / 1000, "07_output_tokens.png",
             "Output tokens track new code: reuse treatments generate less",
             "output tokens per 10-step domain, thousands (median)", lambda m: f"{m:.0f}k",
             "tokens, not dollars: the two machines' CLIs price the same tokens differently")
    fig_flow()
    fig_failures()
    fig_external()
    tables()
