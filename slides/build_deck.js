// Build slides/talk.pptx from slides/figs/*.png.
//   NODE_PATH=<dir with pptxgenjs> node slides/build_deck.js <path to apply_theme.js>
// Numbers match slides/tables.md (python3 slides/make_figs.py), results as of 2026-11-23.
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const HERE = __dirname;
const FIG = (f) => path.join(HERE, "figs", f);
// DECK_FONT=Arial DECK_OUT=talk-google.pptx gives a copy for Google Slides (it always has Arial).
const FONT = process.env.DECK_FONT || "Calibri";
const OUT = path.join(HERE, process.env.DECK_OUT || "talk.pptx");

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
    { text: { text: "CSC591 · Group 6 · Timm hypothesis",
        options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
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

// ======================================================= 1. title
pres.addSection({ title: "Question and setup" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Question and setup" });
s.addText("Does a good library make an LLM write less code?", { placeholder: "title" });
s.addText("Testing the Timm hypothesis on 3 MOOT datasets", { placeholder: "body" });
s.addText([DOT(HEX.py), { text: "plain Python      ", options: {} }, DOT(HEX.sk),
           { text: "scikit-learn      " }, DOT(HEX.ezr), { text: "ezr" }],
  box({ x: 0.8, y: 4.9, w: 8, h: 0.4, fontSize: 16, color: "C9D1D9" }));
s.addText("Group 6 · [names] · CSC591 · 23 Nov 2026",
  box({ x: 0.8, y: 6.4, w: 11, h: 0.4, fontSize: 16, color: "8B949E" }));
s.addNotes("Hi, we're group 6. Like everyone, we tested whether a good library helps an LLM write less code. We'll show our datasets, how good the model was, what we found, and where we are with T7.");

// ======================================================= 2. our datasets + choices
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Question and setup" });
s.addText("Our 3 datasets, in the order we ran them", { placeholder: "title" });
table(s, [
  ["#", "Dataset", "Client", "Rows used", "Goals"],
  ["1", "SS-W", "Compiler engineer tuning 16 LLVM flags", "1000 of 65,536", "2"],
  ["2", "players", "Football scout looking for penalty takers", "1000 of 17,737", "2"],
  ["3", "marketing", "Retail manager targeting campaigns", "1000 of 2,205", "8"],
], { x: 0.6, y: 1.5, w: 12.1, colW: [0.5, 1.6, 6.0, 2.4, 1.6], fontSize: 16, rowH: 0.55 });
s.addText("What we did differently from the spec", box({ x: 0.6, y: 3.95, w: 12.1, h: 0.4,
  fontSize: 18, bold: true }));
bullets(s, [
  "3–5 runs per treatment instead of 10 (the professor said that was fine)",
  "A random 1000-row sample of each dataset, same 800/200 split for everyone",
  "Model: Claude Haiku 5.5; one try per step, a crash or timeout is a fail",
], { x: 0.6, y: 4.45, w: 7.3, h: 2.2, fontSize: 16 });
stat(s, 8.3, 4.45, 4.4, "780", "steps run (5 runs each, 3 for sklearn)", HEX.py, "Steps stat");
s.addNotes("Our three datasets are SS-W, which is compiler flags, then football players, then marketing. We ran them in that order, so datasets 2 and 3 show whether code carries over. We changed three things from the spec: 3 to 5 runs instead of 10, which the professor allowed, a 1000-row sample of each dataset, and Haiku as the model. In total we ran 780 steps.");

// ======================================================= 4. competency
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Is the model good enough? Mostly yes", { placeholder: "title" });
img(s, "05_competency_by_skill.png", 0.6, 1.55, 8.4, 1.921, "Competency by skill chart");
stat(s, 9.3, 1.55, 3.4, "95%", "of steps ran (740 of 780)", HEX.ezr, "Ran stat");
bullets(s, [
  "Each step is compared to a simple baseline on the same test split",
  "Easy skills beat it 100% of the time; hard ones: fix 46%, spot 56%",
  "Treatments are compared with ezr's same(): Cliff's delta + KS test. If it can't tell them apart, it's a tie",
], { x: 9.3, y: 3.05, w: 3.4, h: 3.7, fontSize: 14 });
s.addNotes("Before comparing code size, we checked the model can actually do the skills. Each step is compared to a simple baseline, like guessing the average. 95% of steps ran. Easy skills like remember and guess beat the baseline every time. Fix and spot were the hardest, around half.");

// ======================================================= 5. runtimes + LOC
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("All 6 LLM treatments: 23M tokens, 6.2 hours, about $4", { placeholder: "title" });
img(s, "01_new_code_by_domain.png", 0.6, 1.5, 6.3, 1.622, "New code by domain chart");
const T = (n, c) => ({ text: n, options: { color: c, bold: true } });
const N = (t) => ({ text: t, options: { align: "right" } });
table(s, [
  ["Treatment", N("LOC / run"), N("Tokens"), N("Time"), N("$"), N("Ran")],
  [T("T1 Python", HEX.py), N("3,020"), N("5.2M"), N("1.3 h"), N("0.95"), N("97%")],
  [T("T2 + reuse", HEX.py), N("2,072"), N("4.4M"), N("1.1 h"), N("0.80"), N("97%")],
  [T("T3 sklearn", HEX.sk), N("2,117"), N("2.2M"), N("0.5 h"), N("0.35"), N("91%")],
  [T("T4 + reuse", HEX.sk), N("1,525"), N("1.9M"), N("0.9 h*"), N("0.31"), N("87%")],
  [T("T5 ezr", HEX.ezr), N("2,213"), N("6.0M"), N("1.6 h"), N("1.13"), N("97%")],
  [T("T6 + reuse", HEX.ezr), N("960"), N("3.5M"), N("0.9 h"), N("0.59"), N("97%")],
  ["T7 by hand", N("[ ]"), N("—"), N("[ ] h"), N("—"), N("—")],
], { x: 7.15, y: 1.55, w: 5.55, colW: [1.35, 1.0, 0.8, 0.95, 0.65, 0.8], fontSize: 14, rowH: 0.45 });
s.addText("LOC / run: median new lines for all 30 steps. Tokens, time and $ are totals over all runs (5 each, 3 for sklearn), priced at Haiku 5.5 list rates. * slowed by rate limits.",
  box({ x: 7.15, y: 5.35, w: 5.55, h: 0.9, fontSize: 12, color: C.text2 }));
s.addNotes("This covers runtime, cost and lines of code. All six LLM treatments together used 23 million tokens, about 6 hours of model time, and about 4 dollars at Haiku's list price. Each dataset took 2 to 7 minutes. ezr with reuse wrote the least code, 960 lines for all 30 steps, about a third of plain Python. The T7 row is our hand-written version, still in progress. We priced tokens ourselves because the two laptops reported cost differently.");

// ======================================================= 6. condition 2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Reuse writes less code, and it is just as correct", { placeholder: "title" });
img(s, "03_condition2_reuse.png", 0.6, 1.5, 8.4, 1.844, "Condition 2 dumbbell chart");
stat(s, 9.55, 1.5, 3.15, "−30%", "Python, overall", HEX.py, "Python stat");
stat(s, 9.55, 2.9, 3.15, "−27%", "sklearn, overall", HEX.sk, "sklearn stat");
stat(s, 9.55, 4.3, 3.15, "−62%", "ezr, overall", HEX.ezr, "ezr stat");
s.addText([B("Condition 2 holds: "), { text: "a real drop in 7 of 9 cells and all 3 overall, with the same pass rate everywhere." }],
  box({ x: 0.6, y: 6.25, w: 12.1, h: 0.6, fontSize: 15 }));
s.addNotes("Condition 2 says reuse should write less code without getting worse. It holds. Reuse wrote less in 7 of 9 cells and in all 3 overall comparisons, and the pass rates were the same. The biggest effect is ezr: 62% less code overall.");

// ======================================================= 7. condition 1
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("But later steps do not get smaller: they get bigger", { placeholder: "title" });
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
  "Condition 1 fails: grows in 6 of 9 cells",
  "Steps 6–10 are just harder skills",
  "Not a win for the rival either",
], { x: 8.25, y: 5.3, w: 4.45, h: 1.5, fontSize: 14 });
s.addNotes("Condition 1 says later steps in a dataset should need less code. That failed: code went up in 6 of 9 cases. But steps 6 to 10 are just harder skills, so this test isn't really fair. The chart shows the real pattern: code drops at each new dataset, then climbs again.");

// ======================================================= 8. what went wrong
pres.addSection({ title: "Caveats and verdict" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Caveats and verdict" });
s.addText("Reuse can also copy a bad idea to the next dataset", { placeholder: "title" });
img(s, "08_flow_failure_players.png", 0.6, 1.45, 7.0, 1.749, "Players flow failure chart");
// failed steps per treatment and skill (same data as 09_failures_heatmap.png)
const heat = (n) => ({ text: String(n), options: { align: "center", bold: n > 0,
  color: n >= 4 ? "FFFFFF" : HEX.ink,
  fill: { color: n === 0 ? "FFFFFF" : n >= 4 ? "2A78D6" : n >= 2 ? "9EC5F0" : "DCEAFB" } } });
const hrow = (t, col, xs) => [T(t, col), ...xs.map(heat)];
const H = (t) => ({ text: t, options: { align: "center" } });
table(s, [
  ["Failed steps", H("flow"), H("fix"), H("guess"), H("race"), H("other")],
  hrow("T1 Python", HEX.py, [4, 0, 0, 0, 1]),
  hrow("T2 + reuse", HEX.py, [5, 0, 0, 0, 0]),
  hrow("T3 sklearn", HEX.sk, [3, 0, 3, 2, 0]),
  hrow("T4 + reuse", HEX.sk, [3, 5, 3, 1, 0]),
  hrow("T5 ezr", HEX.ezr, [0, 4, 0, 0, 1]),
  hrow("T6 + reuse", HEX.ezr, [0, 5, 0, 0, 0]),
], { x: 7.95, y: 1.5, w: 4.75, colW: [1.45, 0.66, 0.66, 0.66, 0.66, 0.66], fontSize: 13, rowH: 0.36 });
bullets(s, [
  "Players flow: 15 of 16 Python and sklearn runs failed, ezr 0 of 10",
  "40 of 780 steps failed, 13 by timing out",
  "We fixed 2 bugs in our harness (PRs #3, #4) without re-running the model",
], { x: 7.95, y: 4.35, w: 4.75, h: 2.4, fontSize: 14 });
s.addNotes("Reuse doesn't only help. On players, the model reused a rule from SS-W that only keeps the very best rows. Players has 2 goals, so no new player ever got kept. 15 of 16 Python and sklearn runs failed this step. ezr never did. We also found and fixed two harness bugs without re-running the model.");

// ======================================================= 10. verdict
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Caveats and verdict" });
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
vcard(4.78, "✓", "2. Reuse wins: yes", "7 of 9 cells, same correctness", "56D364", "Condition 2 card");
vcard(8.76, "…", "3. Transfer: waiting", "Needs T7 on 2+ datasets", "E3B341", "Condition 3 card");
s.addText([B("T7 status: "), { text: "[e.g. SS-W in progress, steps X of 10, Y hours so far]", options: { breakLine: true } },
           B("Next: "), { text: "finish T7 on SS-W, then players" }],
  box({ x: 0.8, y: 4.3, w: 11.7, h: 0.9, fontSize: 16, color: "C9D1D9", paraSpaceAfter: 6 }));
s.addText([B("Caveats: "), { text: "only 3–5 runs each, one model, and the later skills are just bigger" }],
  box({ x: 0.8, y: 5.2, w: 11.7, h: 0.45, fontSize: 16, color: "C9D1D9" }));
s.addText("A good library helps most when moving to a new dataset.",
  box({ x: 0.8, y: 6.0, w: 11.7, h: 0.8, fontSize: 30, bold: true, italic: true, color: "FFFFFF" }));
s.addNotes("So it's a split verdict. Bars falling: no. Reuse winning: yes. Transfer: we need T7 for that. [T7 status here.] Caveats: few runs, one model, and later skills are bigger. Our takeaway: a good library helps most when you move to a new dataset. Thanks!");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
