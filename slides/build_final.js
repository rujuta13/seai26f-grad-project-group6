// Build slides/final.pptx (submission deck, <=15 slides) from slides/figs/*.png.
//   NODE_PATH=<dir with pptxgenjs> node slides/build_final.js <path to apply_theme.js>
// Numbers match slides/tables.md and results/external.md, results as of 2026-11-28.
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const HERE = __dirname;
const FIG = (f) => path.join(HERE, "figs", f);
// DECK_FONT=Arial DECK_OUT=final-google.pptx gives a copy for Google Slides (it always has Arial).
const FONT = process.env.DECK_FONT || "Calibri";
const OUT = path.join(HERE, process.env.DECK_OUT || "final.pptx");

const THEME = {
  name: "SE4AI Talk",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "1F2328", lt1: "FFFFFF", dk2: "57606A", lt2: "F3F5F7",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A",
    accent4: "8250DF", accent5: "BF8700", accent6: "CF222E",
    hlink: "2A78D6", folHlink: "8250DF",
  },
};
const HEX = { ink: "1F2328", muted: "57606A", rule: "D8DEE4", tint: "F3F5F7",
              py: "2A78D6", sk: "EB6834", ezr: "1BAF7A", dark: "1F2328" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Does a good library make an LLM write less code?";
pres.author = "Group 6";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.6,
        fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 },
      text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 11.7, h: 0.8,
        fontSize: 22, color: "C9D1D9", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95,
        fontSize: 28, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 },
      text: "" } },
    { text: { text: "CSC591 · Group 6 · Timm hypothesis · github.com/rujuta13/seai26f-grad-project-group6",
        options: { x: 0.6, y: 7.0, w: 10, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.4, h: 0.3, fontSize: 10, color: HEX.muted, align: "right" },
});

// ---------- helpers ----------
const box = (o) => Object.assign({ isTextBox: true, margin: 0, color: C.text1, fontSize: 16,
                                   valign: "top" }, o);
function bullets(slide, items, o) {
  slide.addText(items.map((t, i) => ({
    text: t, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1, paraSpaceAfter: 8 },
  })), box(Object.assign({ fontSize: 16 }, o)));
}
function img(slide, file, x, y, w, ratio, name) {
  slide.addImage({ path: FIG(file), x, y, w, h: w / ratio, objectName: name,
                   altText: name });
}
function stat(slide, x, y, w, big, label, color, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.25, rectRadius: 0.08,
    fill: { color: C.background2 }, line: { type: "none" }, objectName: name });
  slide.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.3, w: 0.18, h: 0.18,
    fill: { color: color }, line: { type: "none" } });
  slide.addText(big, box({ x: x + 0.55, y: y + 0.12, w: w - 0.7, h: 0.6, fontSize: 30, bold: true }));
  slide.addText(label, box({ x: x + 0.25, y: y + 0.75, w: w - 0.4, h: 0.4, fontSize: 13,
                             color: C.text2 }));
}
function table(slide, rows, o) {
  const fs = o.fontSize || 14;
  const data = rows.map((r, i) => r.map((cell) => {
    const c = typeof cell === "object" ? cell : { text: String(cell) };
    c.options = Object.assign({
      fontSize: fs, color: HEX.ink, fill: { color: i === 0 ? HEX.tint : "FFFFFF" }, bold: i === 0,
      border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: HEX.rule }, { type: "none" }],
      margin: [3, 6, 3, 6], valign: "middle",
    }, c.options || {});
    return c;
  }));
  slide.addTable(data, Object.assign({ autoPage: false }, o));
}
const B = (t) => ({ text: t, options: { bold: true } });
const DOT = (color) => ({ text: "●  ", options: { color } });
const T = (n, c) => ({ text: n, options: { color: c, bold: true } });
const N = (t) => ({ text: t, options: { align: "right" } });
const REPO = "https://github.com/rujuta13/seai26f-grad-project-group6";
function card(slide, x, y, w, h, head, body, color, name, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color: o.fill || C.background2 }, line: { type: "none" }, objectName: name });
  slide.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.3, w: 0.18, h: 0.18,
    fill: { color }, line: { type: "none" } });
  slide.addText(head, box({ x: x + 0.55, y: y + 0.18, w: w - 0.8, h: 0.42, fontSize: 18, bold: true,
                            color: o.ink || C.text1 }));
  slide.addText(body, box({ x: x + 0.25, y: y + 0.7, w: w - 0.5, h: h - 0.85, fontSize: 14,
                            color: o.ink2 || C.text2 }));
}

// ======================================================= 1. title + repo
pres.addSection({ title: "Hypothesis" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Hypothesis" });
s.addText("Does a good library make an LLM write less code?", { placeholder: "title" });
s.addText("Testing the Timm hypothesis on 3 MOOT datasets, 7 ways", { placeholder: "body" });
s.addText([{ text: "Code and data: ", options: { bold: true, color: "FFFFFF" } },
           { text: REPO, options: { hyperlink: { url: REPO }, color: "79C0FF" } }],
  box({ x: 0.8, y: 4.85, w: 11.7, h: 0.45, fontSize: 18, color: "C9D1D9" }));
s.addText([DOT(HEX.py), { text: "plain Python      " }, DOT(HEX.sk),
           { text: "scikit-learn      " }, DOT(HEX.ezr), { text: "ezr      " },
           DOT("C9D1D9"), { text: "by hand (T7)" }],
  box({ x: 0.8, y: 5.5, w: 11, h: 0.4, fontSize: 16, color: "C9D1D9" }));
s.addText("Group 6 · [names] · CSC591 · December 2026",
  box({ x: 0.8, y: 6.4, w: 11, h: 0.4, fontSize: 16, color: "8B949E" }));
s.addNotes("Group 6. The question: does a well-factored library make each new AI skill cheaper to write? Everything we ran is in the public repo on this slide.");

// ======================================================= 2. hypothesis + expectations
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hypothesis" });
s.addText("Two hypotheses, and what each predicts", { placeholder: "title" });
card(s, 0.6, 1.45, 5.9, 1.65, "Timm hypothesis",
  "The ten skills are one machine (cluster, tree, leaf) wearing ten hats. A well-factored library means less new code per skill, and fewer errors.",
  HEX.ezr, "Timm card");
card(s, 6.8, 1.45, 5.9, 1.65, "Rival",
  "The ten skills are ten separate problems. Skill i+1 costs about the same, whoever writes it and whatever library sits underneath.",
  HEX.sk, "Rival card");
table(s, [
  ["Win condition (pre-registered 15 Nov, before any code)", "Timm expects", "Rival expects", "Tested with"],
  ["1. Bars fall: later steps in a domain need less new code", "last 5 < first 5", "tie", "T2, T4, T6, T7"],
  ["2. Reuse beats no-reuse, and is no less correct", "2<1, 4<3, 6<5", "tie", "T1–T6"],
  ["3. Transfer: domains 2 and 3 need under half of domain 1's code", "< 50%", "about 100%", "T7"],
], { x: 0.6, y: 3.4, w: 12.1, colW: [6.1, 2.2, 1.7, 2.1], fontSize: 14, rowH: 0.5 });
s.addText([B("Timm wins "), { text: "if all three hold. " }, B("Rival wins "),
           { text: "if 1 and 2 are both ties. " }, B("Anything else "),
           { text: "is a split verdict, reported as such. Differences count only when ezr's same() (Cliff's delta + KS) certifies them." }],
  box({ x: 0.6, y: 5.65, w: 12.1, h: 0.9, fontSize: 15 }));
s.addNotes("We wrote these conditions down on 15 November, before any skill code existed, and committed them. Condition 3 needs the hand-written treatment T7.");

// ======================================================= 3. setup
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hypothesis" });
s.addText("Setup: 3 clients, 10 skills each, 7 treatments", { placeholder: "title" });
table(s, [
  ["#", "Dataset", "Client", "Rows used", "Goals"],
  ["1", "SS-W", "Compiler engineer tuning 16 LLVM flags", "1000 of 65,536", "2"],
  ["2", "players", "Football scout looking for penalty takers", "1000 of 17,737", "2"],
  ["3", "marketing", "Retail manager targeting campaigns", "1000 of 2,205", "8"],
], { x: 0.6, y: 1.5, w: 7.4, colW: [0.4, 1.2, 3.5, 1.6, 0.7], fontSize: 13, rowH: 0.5 });
table(s, [
  ["", "No reuse", "Reuse earlier steps"],
  [T("plain Python", HEX.py), "T1", "T2"],
  [T("scikit-learn", HEX.sk), "T3", "T4"],
  [T("ezr", HEX.ezr), "T5", "T6"],
  [B("by hand"), "", "T7"],
], { x: 8.4, y: 1.5, w: 4.3, colW: [1.6, 1.2, 1.5], fontSize: 13, rowH: 0.42 });
s.addText("Changes from the spec (dated amendments in docs/claim.md)", box({ x: 0.6, y: 4.05,
  w: 7.4, h: 0.4, fontSize: 18, bold: true }));
bullets(s, [
  "3–5 runs per LLM treatment, not 10 (the instructor allowed it)",
  "A seeded 1000-row sample per dataset; the same 800/200 split for every treatment",
  "Model: Claude Haiku 5.5, one fresh call per step; a crash or timeout is a fail",
  "The fix scorer was replaced after we saw results (see Lessons)",
], { x: 0.6, y: 4.55, w: 7.4, h: 2.2, fontSize: 15 });
stat(s, 8.4, 4.55, 4.3, "780", "LLM steps run (T1–T6)", HEX.py, "Steps stat");
s.addNotes("Three datasets, run in order, so domains 2 and 3 show whether code carries over. Six LLM treatments cross three libraries with reuse or not. T7 is written by hand. Every departure from the spec is a dated amendment, never an edit.");

// ======================================================= 4. metrics: internal vs external
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hypothesis" });
s.addText("We measure the build and what the client gets", { placeholder: "title" });
s.addText([B("Internal (the build): "), { text: "new lines of code, tokens, dollars, minutes, crashes and timeouts." }],
  box({ x: 0.6, y: 1.4, w: 12.1, h: 0.4, fontSize: 15 }));
s.addText([B("External (the client): "), { text: "one per skill, scored by our harness on the shared 200-row test split, against a naive baseline:" }],
  box({ x: 0.6, y: 1.8, w: 12.1, h: 0.4, fontSize: 15 }));
table(s, [
  ["Skill", "External metric", "What the client gets", "Baseline"],
  ["remember", "pick quality", "distance-to-heaven of the rows it calls best", "all rows"],
  ["guess", "MAE, hit rate", "error of its guess; share of truths inside its range", "train mean"],
  ["certify", "false alarm, miss", "says \"different\" on A/A pairs; misses a real 1-sd shift", "coin toss"],
  ["flow", "kept quality, drift caught", "how good the streamed rows it keeps are; drift warnings", "keep all"],
  ["blame", "blame accuracy", "how much its top-3 blamed inputs really move the goals", "avg input"],
  ["choose", "pick quality, regret", "how good its pick is after only 30 labels", "best of 30 random"],
  ["fix", "after-fix quality", "how good the worst rows are after its repair", "before repair"],
  ["spot", "precision@10", "of its 10 most suspicious rows, how many are planted glitches", "random (5%)"],
], { x: 0.6, y: 2.3, w: 12.1, colW: [1.4, 2.6, 6.0, 2.1], fontSize: 13, rowH: 0.42 });
s.addText("justify and race have no external score: justify needs a human judge, race reports numbers the code computes about itself. Distance-to-heaven: 0 = best on every goal, 1 = worst.",
  box({ x: 0.6, y: 6.2, w: 12.1, h: 0.6, fontSize: 12, color: C.text2 }));
s.addNotes("Fenton's split. Internal metrics guide the build. External metrics say whether the client gets anything useful. Each skill has its own: precision at 10 for spotting glitches, MAE and hit rate for guessing, false alarms and misses for certifying, and so on.");

// ======================================================= 5. internal: LOC, tokens, time, $
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Internal: reuse cuts code; six treatments cost under $20", { placeholder: "title" });
img(s, "01_new_code_by_domain.png", 0.6, 1.5, 6.3, 1.622, "New code by domain chart");
table(s, [
  ["Treatment", N("LOC / run"), N("Tokens"), N("Time"), N("$"), N("Ran")],
  [T("T1 Python", HEX.py), N("3,020"), N("5.2M"), N("1.3 h"), N("0.95"), N("97%")],
  [T("T2 + reuse", HEX.py), N("2,072"), N("4.4M"), N("1.1 h"), N("0.80"), N("97%")],
  [T("T3 sklearn", HEX.sk), N("2,117"), N("2.2M"), N("0.5 h"), N("0.35"), N("91%")],
  [T("T4 + reuse", HEX.sk), N("1,525"), N("1.9M"), N("0.9 h*"), N("0.31"), N("87%")],
  [T("T5 ezr", HEX.ezr), N("2,213"), N("6.0M"), N("1.6 h"), N("1.13"), N("97%")],
  [T("T6 + reuse", HEX.ezr), N("960"), N("3.5M"), N("0.9 h"), N("0.59"), N("97%")],
  ["T7 by hand", N("[ ]"), N("—"), N("[ ] h"), N("—"), N("[ ]")],
], { x: 7.15, y: 1.55, w: 5.55, colW: [1.35, 1.0, 0.8, 0.95, 0.65, 0.8], fontSize: 14, rowH: 0.45 });
s.addText("LOC / run: median new lines over all 30 steps. Tokens, time and $ are totals over all runs (5 each, 3 for sklearn), $ priced at Haiku 5.5 list rates. Time for T7 is human hours. * slowed by rate limits.",
  box({ x: 7.15, y: 5.35, w: 5.55, h: 1.0, fontSize: 12, color: C.text2 }));
s.addNotes("Internal metrics. ezr with reuse wrote the least code: 960 lines for all 30 steps, a third of plain Python. All six LLM treatments together: 23 million tokens and about 6 hours. T7 numbers go in the empty row.");

// ======================================================= 6. condition 2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Condition 2 holds: reuse writes less code", { placeholder: "title" });
img(s, "03_condition2_reuse.png", 0.6, 1.5, 8.4, 1.844, "Condition 2 dumbbell chart");
stat(s, 9.55, 1.5, 3.15, "−30%", "Python, overall", HEX.py, "Python stat");
stat(s, 9.55, 2.9, 3.15, "−27%", "sklearn, overall", HEX.sk, "sklearn stat");
stat(s, 9.55, 4.3, 3.15, "−62%", "ezr, overall", HEX.ezr, "ezr stat");
s.addText([B("Holds in 10 of 12 cells "), { text: "(7 of 9 domains, 3 of 3 overall), with no certified drop in correctness. Misses: Python on SS-W, sklearn on players (ties)." }],
  box({ x: 0.6, y: 6.2, w: 12.1, h: 0.6, fontSize: 15 }));
s.addNotes("Reuse wrote less in 10 of 12 comparisons and was never certified less correct. The biggest effect is ezr, 62% less code overall.");

// ======================================================= 7. condition 1
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Condition 1 fails: later steps get bigger, not smaller", { placeholder: "title" });
img(s, "02_new_code_per_step.png", 0.6, 1.45, 7.3, 1.676, "New code per step chart");
const R = (t) => ({ text: t, options: { bold: t === "rises" } });
table(s, [
  ["", "Dataset", "First 5", "Last 5", "Result"],
  [T("T2", HEX.py), "SS-W", "99", "141", R("rises")],
  [T("T2", HEX.py), "players", "48", "59", R("tie")],
  [T("T2", HEX.py), "marketing", "31", "61", R("rises")],
  [T("T4", HEX.sk), "SS-W", "63", "107", R("rises")],
  [T("T4", HEX.sk), "players", "38", "54", R("tie")],
  [T("T4", HEX.sk), "marketing", "23", "51", R("rises")],
  [T("T6", HEX.ezr), "SS-W", "37", "71", R("rises")],
  [T("T6", HEX.ezr), "players", "15", "26", R("tie")],
  [T("T6", HEX.ezr), "marketing", "15", "28", R("rises")],
], { x: 8.25, y: 1.5, w: 4.45, colW: [0.55, 1.2, 0.9, 0.9, 0.9], fontSize: 13, rowH: 0.36 });
bullets(s, [
  "Rises in 6 of 9 cells, ties in 3",
  "Steps 6–10 are harder skills: a confound",
  "Not a rival win either (needs ties)",
], { x: 8.25, y: 5.3, w: 4.45, h: 1.5, fontSize: 14 });
s.addNotes("Later steps need more code, not less, in 6 of 9 cells. But the later skills are simply bigger, so this is confounded. The chart shows the real pattern: code drops at each new dataset, then climbs within it.");

// ======================================================= 8. external: competency
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("External: is the code any use to the client?", { placeholder: "title" });
img(s, "05_competency_by_skill.png", 0.6, 1.5, 8.4, 1.921, "Competency by skill chart");
stat(s, 9.3, 1.5, 3.4, "95%", "of steps ran (740 of 780)", HEX.ezr, "Ran stat");
bullets(s, [
  "Easy skills beat their baseline every time",
  "spot is weakest: ezr code flags 0 of 10 planted glitches, below random (5%)",
  "fix usually helps, but only a little off SS-W (0.80 → 0.78 on players)",
  "Prudence check passed: mostly not rubbish, except spot",
], { x: 9.3, y: 2.95, w: 3.4, h: 3.85, fontSize: 14 });
s.addNotes("This is the are-we-producing-rubbish check. Most skills beat a naive baseline. The exception is spotting glitches: the ezr treatments' code found none of the ten planted glitches, worse than picking at random.");

// ======================================================= 9. external: ranks
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("No treatment is best for the client at everything", { placeholder: "title" });
img(s, "10_external_ranks.png", 0.6, 1.5, 8.5, 2.167, "External metric ranks heatmap");
card(s, 9.4, 1.5, 3.3, 1.6, "Overall: six-way tie", "Pooled over every counted skill, same() cannot separate T1–T6.", HEX.py, "Overall card");
card(s, 9.4, 3.3, 3.3, 1.6, "Reuse costs nothing", "Each reuse twin ties its no-reuse twin on what the client gets.", HEX.ezr, "Twins card");
card(s, 9.4, 5.1, 3.3, 1.6, "T4 best most often", "sklearn + reuse is rank 1 on 4 of 7 skills; ezr wins flow and fix.", HEX.sk, "T4 card");
s.addText("Each trial's score becomes its standing among all trials of that step, so the three domains pool. certify is hatched: every treatment is at its ceiling, so it is not counted.",
  box({ x: 0.6, y: 5.6, w: 8.5, h: 0.9, fontSize: 12, color: C.text2 }));
s.addNotes("Ranks per skill, from ezr's same over the three domains and all repeats. Each trial's score becomes its standing among all trials of that step, so domains can pool. No treatment wins everything; overall all six tie; and reuse never costs the client anything. Certify is shown but not counted: every treatment is at its ceiling.");

// ======================================================= 10. T7
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("T7, by hand: [headline once done]", { placeholder: "title" });
table(s, [
  ["Domain", N("Steps done"), N("New LOC"), N("Hours"), N("Beat baseline"), N("Rank vs T1–T6")],
  ["SS-W", N("[ ] / 10"), N("[ ]"), N("[ ]"), N("[ ] / 8"), N("[ ]")],
  ["players", N("[ ] / 10"), N("[ ]"), N("[ ]"), N("[ ] / 8"), N("[ ]")],
  ["marketing", N("[ ] / 10"), N("[ ]"), N("[ ]"), N("[ ] / 8"), N("[ ]")],
], { x: 0.6, y: 1.5, w: 12.1, colW: [2.1, 1.9, 1.9, 1.7, 2.2, 2.3], fontSize: 15, rowH: 0.55 });
card(s, 0.6, 4.0, 5.9, 2.7, "Condition 3: transfer",
  "Domains 2 and 3 need under half of domain 1's new code?\n\n[ result: players [ ]%, marketing [ ]% of SS-W ]",
  "8B949E", "Condition 3 card");
card(s, 6.8, 4.0, 5.9, 2.7, "What writing it taught us",
  "[ what really needed to happen, in your words: which skills reused the library, which needed new ideas ]",
  "8B949E", "T7 lesson card");
s.addNotes("[T7: one run, written by hand, LLM used only as a search engine or tutor. Fill in from the harness once src/ is scored as treatment 7.]");

// ======================================================= 11. budget
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Budget: set at $100, spent under $20", { placeholder: "title" });
stat(s, 0.6, 1.5, 3.85, "$100", "budget, set before the runs", "8B949E", "Budget stat");
stat(s, 4.72, 1.5, 3.85, "$18", "spent, as the CLIs reported it", HEX.py, "Spent stat");
stat(s, 8.85, 1.5, 3.85, "23M", "tokens (≈ $4 at list price)", HEX.ezr, "Tokens stat");
card(s, 0.6, 3.1, 5.9, 2.9, "What we did",
  "3–5 runs per treatment, one model (Haiku 5.5), a 1000-row sample per dataset. T3 and T4 got 3 runs. Every repair step was re-scored from saved code, at no LLM cost.",
  HEX.py, "Did card");
card(s, 6.8, 3.1, 5.9, 2.9, "With more money, we would",
  "Run 10 repeats as pre-registered, about 2–3× today's spend, so same() can certify smaller gaps. Bring T3 and T4 to 5 runs. Repeat T1–T6 with a stronger model (e.g. Sonnet) to test whether spot's failures are the model or the library. Use larger samples than 1000 rows.",
  HEX.ezr, "More money card");
s.addNotes("We set the budget first and stayed far under it. The two machines' CLIs price the same tokens differently, so we report the higher figure, 18 dollars. Priced at list rates it is about 4 dollars.");

// ======================================================= 12. lesson: library defines good
pres.addSection({ title: "Lessons" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Lessons" });
s.addText("Lesson 1: the library decides what \"good\" means", { placeholder: "title" });
img(s, "08_flow_failure_players.png", 0.6, 1.45, 7.0, 1.749, "Players flow failure chart");
bullets(s, [
  "Ask: \"keep the ones worth keeping\". Python and sklearn code read it as \"nobody seen so far beats it on both goals\"",
  "On players that keeps nobody: 0 of 200 test rows qualify. 15 of 16 runs failed",
  "ezr code read it as distance-to-heaven, ezr's own idea of good: kept rows every time, 0 of 10 failed",
  "A library ships a vocabulary, not just functions",
], { x: 7.95, y: 1.5, w: 4.75, h: 5.3, fontSize: 15 });
s.addNotes("The clearest effect of a library on what the client gets. The same ask produced a rule that can never fire on players unless the library offered a better notion of good.");

// ======================================================= 13. lesson: check what the score measures
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Lessons" });
s.addText("Lesson 2: check what each score measures before trusting it", { placeholder: "title" });
card(s, 0.6, 1.5, 3.85, 2.9, "fix: our scorer was blind",
  "It judged a repair by the nearest real row. With 55 inputs that is almost always the original row: 35 of 41 repairs on players and marketing scored exactly their baseline. Replaced and re-scored all 78 steps from saved code: $0.",
  HEX.sk, "Fix lesson card");
card(s, 4.72, 1.5, 3.85, 2.9, "certify: too easy to rank",
  "A 1-sd shift with 30 samples: most runs make 1 error in 40. Ranks there rest on one or two outliers, so it is shown but not counted.",
  HEX.py, "Certify lesson card");
card(s, 8.85, 1.5, 3.85, 2.9, "Text, not numbers",
  "Some sklearn runs returned \"0\" for 0.0; the old scorer silently gave those repairs arbitrary scores. We now read values the way the harness reads a csv.",
  HEX.ezr, "Text lesson card");
s.addText([B("Internal metrics never showed any of this. "), { text: "All three steps ran, quickly, with no crash. Only the external metrics, checked by hand, did. Every change is a dated amendment, with old and new numbers." }],
  box({ x: 0.6, y: 4.75, w: 12.1, h: 1.2, fontSize: 16 }));
s.addNotes("We should have hand-checked each score before scaling up. Found after the runs, fixed without new LLM calls, and documented as an amendment, not an edit.");

// ======================================================= 14. verdict
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Lessons" });
s.addText("Split verdict", box({ x: 0.8, y: 0.5, w: 11.7, h: 0.8, fontSize: 36, bold: true,
                                 color: C.background1 }));
const vcard = (x, sym, head, body, col, name) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 3.75, h: 2.4, rectRadius: 0.08,
    fill: { color: "2D333B" }, line: { type: "none" }, objectName: name });
  s.addText(sym, box({ x: x + 0.3, y: 1.8, w: 1, h: 0.6, fontSize: 32, bold: true, color: col }));
  s.addText(head, box({ x: x + 0.3, y: 2.5, w: 3.2, h: 0.4, fontSize: 18, bold: true, color: "FFFFFF" }));
  s.addText(body, box({ x: x + 0.3, y: 2.95, w: 3.2, h: 0.9, fontSize: 14, color: "C9D1D9" }));
};
vcard(0.8, "✗", "1. Bars fall: no", "Code grows in 6 of 9 cells", "FF8182", "Condition 1 card");
vcard(4.78, "✓", "2. Reuse wins: yes", "10 of 12 cells; the client loses nothing", "56D364", "Condition 2 card");
vcard(8.76, "…", "3. Transfer: [ ]", "[ T7 result ]", "E3B341", "Condition 3 card");
s.addText([B("Caveats: "), { text: "3–5 runs each, one model, later skills are bigger, and the fix scorer was changed after seeing results" }],
  box({ x: 0.8, y: 4.4, w: 11.7, h: 0.8, fontSize: 16, color: "C9D1D9" }));
s.addText("A good library writes less code and costs the client nothing.",
  box({ x: 0.8, y: 5.6, w: 11.7, h: 0.9, fontSize: 30, bold: true, italic: true, color: "FFFFFF" }));
s.addNotes("Split verdict, as pre-registered: condition 1 fails, condition 2 holds on code size and on what the client gets, condition 3 waits on T7.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
