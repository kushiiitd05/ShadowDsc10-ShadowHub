// End-term deck for CSE558, group DSC 10: 9 rubric slides (+ cover and backup), IIIT-Delhi theme.
// Every number comes from 3_endsem/results/, 3_endsem/protocol_check/ or report/main.pdf (see docs/PRESENTATION_BRIEF.md).
// Build:  NODE_PATH=<dir with pptxgenjs, jszip> node build_deck.js   (then: python make_pdf.py)
"use strict";
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const HERE = __dirname;
const FIG = (f) => path.join(HERE, "..", "figures", f);
const ASSET = (f) => path.join(HERE, "assets", f);
const OUT = path.join(HERE, "DSC10_endterm.pptx");

const THEME = {
  name: "IIIT-Delhi DSC10",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "333333", lt1: "FFFFFF", dk2: "1E5B57", lt2: "EFF6F6",
    accent1: "1F8A84", accent2: "3FADA8", accent3: "808080", accent4: "C77800", accent5: "CFE6E4", accent6: "4D4D4D",
    hlink: "1F8A84", folHlink: "1E5B57",
  },
};
const HEX = { teal: "1F8A84", logo: "3FADA8", dark: "1E5B57", tint: "EFF6F6", line: "D3E3E1", grey: "666666",
              soft: "9A9A9A", ink: "333333", amber: "C77800", amberTint: "FBF2E3", white: "FFFFFF", rule: "DADADA" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5 in
pres.title = "Smaller data, same forecast: coresets and the final forecaster (DSC 10)";
pres.author = "Group DSC 10";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "COVER",
  background: { color: HEX.logo },
  objects: [
    { image: { x: 7.95, y: 2.85, w: 5.38, h: 4.65, path: ASSET("motif_white.png"), sizing: { type: "crop", w: 5.38, h: 4.65 } } },
    { image: { x: 0.7, y: 5.85, w: 1.3, h: 0.65, path: ASSET("iiitd_insignia_white.png") } },
    { text: { text: "INDRAPRASTHA INSTITUTE of INFORMATION TECHNOLOGY DELHI",
              options: { x: 0.7, y: 6.55, w: 6.0, h: 0.35, fontSize: 10, bold: true, color: HEX.white, margin: 0, charSpacing: 1 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.65, w: 10.8, h: 1.75, fontSize: 34, bold: true,
                                color: HEX.white, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.white },
  objects: [
    { image: { x: 10.55, y: 5.35, w: 2.78, h: 2.15, path: ASSET("motif_teal.png"), sizing: { type: "crop", w: 2.78, h: 2.15 } } },
    { image: { x: 11.78, y: 0.42, w: 0.96, h: 0.48, path: FIG("iiitd_insignia.png") } },
    { line: { x: 0.6, y: 1.18, w: 12.13, h: 0, line: { color: HEX.rule, width: 0.75 } } },
    { text: { text: "DSC 10  ·  Smaller data, same forecast  ·  CSE558 End-term, Monsoon 2026",
              options: { x: 1.3, y: 7.02, w: 8.0, h: 0.3, fontSize: 10, color: HEX.soft, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.36, w: 10.95, h: 0.75, fontSize: 28, bold: true,
                                color: HEX.dark, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

// ------------------------------------------------------------------ helpers
let objCount = 0;
const name = (p) => `${p}_${++objCount}`;

function card(s, x, y, w, h, opt = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, objectName: name("card"),
    fill: { color: opt.fill || HEX.tint }, line: { color: opt.line || HEX.line, width: 0.75 } });
}
function text(s, t, x, y, w, h, opt = {}) {
  s.addText(t, { x, y, w, h, isTextBox: true, margin: opt.margin ?? 0, fontSize: opt.size || 14, color: opt.color || HEX.ink,
    bold: !!opt.bold, italic: !!opt.italic, align: opt.align || "left", valign: opt.valign || "top",
    paraSpaceAfter: opt.after ?? 4, objectName: name("text"), fontFace: opt.font, breakLine: false, fit: "none" });
}
function headed(s, x, y, w, h, head, body, opt = {}) {
  card(s, x, y, w, h, opt);
  text(s, head, x + 0.2, y + 0.14, w - 0.4, 0.34, { size: 15, bold: true, color: opt.headColor || HEX.dark });
  text(s, body, x + 0.2, y + 0.5, w - 0.4, h - 0.62, { size: opt.size || 13, color: HEX.ink });
}
function darkBar(s, x, y, w, h, label, body) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.05, fill: { color: HEX.dark }, line: { color: HEX.dark }, objectName: name("bar") });
  text(s, [{ text: label + "  ", options: { bold: true } }, { text: body }], x + 0.25, y, w - 0.5, h, { size: 15, color: HEX.white, valign: "middle" });
}
function stat(s, x, y, w, big, label, opt = {}) {
  text(s, big, x, y, w, 0.75, { size: opt.size || 40, bold: true, color: opt.color || HEX.teal });
  text(s, label, x, y + 0.78, w, 0.6, { size: 12, color: HEX.grey });
}
function source(s, t) { text(s, "Source: " + t, 0.6, 6.66, 9.6, 0.28, { size: 10, color: HEX.soft, italic: true }); }
function figure(s, file, x, y, w, aspect, alt) {
  s.addImage({ path: file, x, y, w, h: w / aspect, altText: alt, objectName: name("figure") });
}
function circleNum(s, x, y, n) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.46, h: 0.46, fill: { color: HEX.teal }, line: { color: HEX.teal }, objectName: name("num") });
  text(s, String(n), x, y, 0.46, 0.46, { size: 16, bold: true, color: HEX.white, align: "center", valign: "middle" });
}
function table(s, rows, x, y, w, colW, opt = {}) {
  const head = rows[0].map((c) => ({ text: c, options: { bold: true, color: HEX.white, fill: { color: HEX.logo }, fontSize: opt.head || 12 } }));
  const body = rows.slice(1).map((r, i) => r.map((c) => {
    const hi = opt.highlight === i;
    return { text: c, options: { fontSize: opt.size || 13, color: hi ? HEX.dark : HEX.ink, bold: hi, fill: { color: hi ? "DCEFED" : HEX.white } } };
  }));
  s.addTable([head, ...body], { x, y, w, colW, border: { type: "solid", pt: 0.5, color: HEX.line }, margin: 0.06,
    valign: "middle", rowH: opt.rowH || 0.38, objectName: name("table"), autoPage: false });
}
let slideNo = 0;
function contentSlide(title, notes, label) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: currentSection });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  const tag = label || `${++slideNo} / 9`;   // the nine rubric slides are numbered 1-9; backup slides carry B1-B3
  text(s, tag, 0.6, 7.02, 0.65, 0.3, { size: 10, bold: true, color: HEX.teal });
  return s;
}
let currentSection = "Cover";

// ------------------------------------------------------------------ cover (number 0, not counted)
pres.addSection({ title: "Cover" });
{
  const s = pres.addSlide({ masterName: "COVER", sectionTitle: "Cover" });
  s.addText("Smaller data, same forecast: coresets for 42-day hub demand, and a blended forecaster", { placeholder: "title" });
  text(s, "CSE558 Data Science  ·  End-Term Project Presentation  ·  Monsoon 2026", 0.7, 2.62, 9.5, 0.4, { size: 16, color: HEX.white });
  text(s, "Group DSC 10", 0.7, 3.25, 5, 0.4, { size: 20, bold: true, color: HEX.white });
  s.addShape(pres.shapes.LINE, { x: 0.7, y: 3.72, w: 6.4, h: 0, line: { color: HEX.white, width: 0.75 }, objectName: name("rule") });
  const team = [["Manya Chaturvedi", "2023312"], ["Kush Tokas", "2023296"], ["Akash Adur", "2024053"], ["Anusha Rana", "2023114"], ["Sanjeev", "2023483"]];
  team.forEach(([n, r], i) => {
    text(s, n, 0.7, 3.85 + i * 0.36, 4.0, 0.34, { size: 14, color: HEX.white });
    text(s, r, 4.9, 3.85 + i * 0.36, 2.2, 0.34, { size: 14, color: HEX.white });
  });
  s.addNotes("Introduce the group. Two tracks: Track A is the course rubric (coresets for a fixed LightGBM), Track B is the forecaster we submit (the audited blend of tuned LightGBM and TabPFN-TS). 7 minutes, 9 slides.");
}

// ------------------------------------------------------------------ 1. data and problem
pres.addSection({ title: "Rubric" }); currentSection = "Rubric";
{
  const s = contentSlide("1,115 hubs, 42 days ahead, one fixed time split",
    "Each row is one hub on one future day, seen from a forecast origin. Features use history up to the origin only, plus flags the business knows in advance: open days, promotions, holidays. We split once by time and never move the split. The last origin before the test window (27 Mar, labels 28 Mar to 8 May) is held out only to choose the number of rounds; the test window is 9 May to 19 Jun. The test window is a retrospective one: it was also one of our development folds. We re-took every model decision that used it, without it, and none changed. The coreset rounds, ridge lambda and sensitivities used training data only.");
  stat(s, 0.6, 1.45, 2.6, "1,115", "retail hubs, daily orders\n1 Jan 2013 – 19 Jun 2015");
  stat(s, 3.45, 1.45, 2.4, "42 days", "forecast horizon from\neach origin");
  stat(s, 6.15, 1.45, 3.6, "387.7 M", "cells after encoding:\n1,133,640 rows × 342 columns");
  // timeline of the fixed split
  const ty = 3.35, x0 = 0.6, x1 = 12.73, total = x1 - x0;
  const seg = [[0.68, "Training labels  ·  Jan 2013 – 27 Mar 2015", HEX.teal, HEX.white],
               [0.15, "Tuning holdout\n28 Mar – 8 May", "B7DCD9", HEX.dark],
               [0.17, "Retrospective test\n9 May – 19 Jun\n46,830 rows", HEX.dark, HEX.white]];
  let cx = x0;
  seg.forEach(([frac, label, fill, col]) => {
    const w = total * frac - 0.04;
    s.addShape(pres.shapes.RECTANGLE, { x: cx, y: ty, w, h: 0.78, fill: { color: fill }, line: { color: fill }, objectName: name("seg") });
    text(s, label, cx + 0.12, ty, w - 0.2, 0.78, { size: label.includes("Retrospective") ? 12 : 13, bold: true, color: col, valign: "middle" });
    cx += total * frac;
  });
  text(s, "Fixed once, before any end-term run; every method and every repeat uses this split. Test rows are only scored. The window was also development fold 4; no decision changes without it.", 0.6, 4.2, 11.8, 0.4, { size: 12, color: HEX.grey, italic: true });
  darkBar(s, 0.6, 4.75, 7.3, 1.05, "Problem", "For each hub, predict log(1 + orders) on each of the next 42 days after a forecast origin. Metric: RMSLE, lower is better.");
  headed(s, 8.15, 4.75, 4.58, 1.75, "Why a log target and a time split", "Volumes are skewed and errors are relative. A random split would leak the future into training.", { size: 13 });
  source(s, "report §1; results/leakage_check_without_fold4.csv; ledger section E");
}

// ------------------------------------------------------------------ 2. model
{
  const s = contentSlide("LightGBM is our x*: 36% lower test RMSLE than ridge",
    "Demand depends on interactions such as weekday by promotion by hub, and trees learn them without hand-made products. Ridge is our second model because coreset theory is exact for it, so it checks our implementation. Our midterm found the promotion lift drops from 60% on Monday to 22% on Friday, which fits how much these trees use weekday and promotion together. On the right: the hub by weekday by promotion profile carries 46% of the split gain, recent rolling levels 22%, the promotion calendar 8%. Gain is not causal, and correlated columns share credit. On the replication window the tree model is 37.6% below ridge.");
  table(s, [["Full model, test split", "RMSLE", "excl. open-0", "R² (log)", "Fit time"],
            ["LightGBM x*", "0.1022", "0.0932", "0.9992", "59.7 s"],
            ["Ridge", "0.1592", "0.1539", "0.9980", "4.3 s"]], 0.6, 1.5, 6.6, [2.2, 1.0, 1.25, 1.05, 1.1], { highlight: 0, rowH: 0.42 });
  text(s, "Replication on an untouched autumn-2014 window: LightGBM 0.0932, ridge 0.1493 (37.6% lower).", 0.6, 2.8, 6.6, 0.25, { size: 11, color: HEX.grey, italic: true });
  headed(s, 0.6, 3.05, 3.2, 1.75, "Why trees", "A hub's day is mostly \"this hub, this weekday, with or without a promotion\", scaled by its recent level.");
  headed(s, 4.0, 3.05, 3.2, 1.75, "Why ridge too", "Coreset theory is exact for ridge, so it tests our implementation.");
  headed(s, 0.6, 5.0, 6.6, 1.45, "Link to our midterm", "Promotion lift falls from 60% on Monday to 22% on Friday: weekday and promotion must be modelled together.");
  figure(s, FIG("fig_feature_groups.png"), 7.55, 1.5, 5.18, 1.636, "Share of split gain by feature group");
  text(s, "Split gain by feature group: hub × weekday × promotion 46%, rolling levels 22%, promotion calendar 8%", 7.55, 4.75, 5.18, 0.6, { size: 12, color: HEX.grey });
  source(s, "results/endterm_run1_results.csv, results/feature_group_importance.csv; test = retrospective test window (fold 4)");
}

// ------------------------------------------------------------------ 3. sampling + plot 1
{
  const s = contentSlide("On fold 4 the coreset beats uniform from 5k to 200k rows",
    "We sample rows with probability proportional to a sensitivity: rows that cheap models fit badly, such as event days, hubs after a gap or promotion jumps, are drawn more often and down-weighted. That suits this data, because the error sits on few days: the 10 worst of 168 forecast days carry 28% of the squared error. At 2k rows it ties: a tree with min child 80 cannot use the weights at that size. A Gaussian sketch doesn't apply, because trees split on original columns. Replication on the untouched autumn-2014 window: the coreset was below uniform at 5k, 10k, 100k and 200k, but not at 25k and 50k (+0.0005, +0.0008). The edge over uniform is small and window-dependent; say so if asked.");
  figure(s, FIG("fig_plot1_rows.png"), 0.6, 1.4, 8.7, 2.31, "Plot 1: test RMSLE vs summary size");
  headed(s, 9.55, 1.4, 3.18, 1.35, "What we sample", "Rows (all 342 columns), 2k to 200k, 5 repeats, median with min–max band.", { size: 12 });
  headed(s, 9.55, 2.9, 3.18, 1.1, "Methods", "Uniform (baseline), hub-stratified, sensitivity coreset.", { size: 12 });
  headed(s, 9.55, 4.15, 3.18, 1.45, "Replication", "Not at 25k and 50k (+0.0008 at 50k): the edge is window-dependent.", { fill: HEX.amberTint, line: "EBD3A8", headColor: HEX.amber, size: 12 });
  card(s, 0.6, 5.35, 2.85, 1.15, { fill: "DCEFED" });
  text(s, [{ text: "0.1070", options: { bold: true, color: HEX.teal, fontSize: 24 } }, { text: "  vs  " }, { text: "0.1102", options: { bold: true, color: HEX.grey, fontSize: 24 } }], 0.8, 5.42, 2.6, 0.5, { size: 14 });
  text(s, "coreset vs uniform at 50k, fold 4 (full data 0.1022)", 0.8, 5.95, 2.55, 0.5, { size: 11, color: HEX.grey });
  headed(s, 3.65, 5.35, 2.85, 1.15, "Why it suits our data", "10 of 168 forecast days carry 28% of the squared error.", { size: 12 });
  headed(s, 6.7, 5.35, 2.6, 1.15, "Columns too", "40 importance columns 0.1102 vs 40 random 0.1770.", { size: 12 });
  source(s, "report Table 2 and Table 4; results/endterm_run1_results.csv; results/trackA_replication_2014autumn/; test = fold 4");
}

// ------------------------------------------------------------------ 4. time
{
  const s = contentSlide("50k coreset rows: 2.75× faster end to end, build included",
    "Speed-up is T_full divided by T_build plus T_train, with T_full = 59.7 seconds. Uniform is faster because it has no build. On fold 4 it was less accurate and needed 100k to 200k rows to match the coreset at 50k; on the replication window it did not. The timings come from a shared server; the ratios are stable, and an exclusive rerun is still pending. On the replication window the 50k coreset is 4.24 times faster than the full fit and uniform 8.29 times; uniform at 100k was as accurate as the 50k coreset there.");
  figure(s, FIG("fig_plot2_time.png"), 0.6, 1.4, 7.1, 2.398, "Plot 2: training time vs summary size");
  darkBar(s, 0.6, 4.55, 7.1, 0.7, "Speed-up", "= T_full ÷ (T_build + T_train),   T_full = 59.7 s");
  text(s, "Uniform has no build step, so it is faster. On fold 4 it needed 100k–200k rows to match the coreset at 50k; on the replication window it did not.", 0.6, 5.42, 7.1, 0.7, { size: 13, color: HEX.ink });
  table(s, [["m", "T_build", "T_train", "RMSLE", "Speed-up", "Uniform"],
            ["10k", "10.2 s", "7.4 s", "0.1170", "3.25×", "8.09×"],
            ["25k", "10.2 s", "9.5 s", "0.1108", "3.05×", "6.28×"],
            ["50k", "10.2 s", "11.4 s", "0.1070", "2.75×", "5.18×"],
            ["100k", "10.2 s", "14.0 s", "0.1058", "2.45×", "4.39×"],
            ["200k", "10.2 s", "21.8 s", "0.1045", "1.85×", "1.63×"]], 7.95, 1.45, 4.78, [0.62, 0.8, 0.8, 0.86, 0.86, 0.84], { highlight: 2, rowH: 0.44, size: 13 });
  card(s, 7.95, 4.75, 4.78, 0.95, { fill: HEX.amberTint, line: "EBD3A8" });
  text(s, "Fold 4 timings from a shared server; an exclusive rerun is pending. Replication window: coreset 4.24× at 50k (uniform 8.29×).", 8.15, 4.82, 4.4, 0.8, { size: 12, color: HEX.amber, valign: "middle" });
  source(s, "results/endterm_run1_speedup.csv; RMSLE on the retrospective test window (fold 4)");
}

// ------------------------------------------------------------------ 5. coreset 1/3
pres.addSection({ title: "Coreset" }); currentSection = "Coreset";
{
  const s = contentSlide("How the coreset is built: five rough models, then sensitivities",
    "Five cheap LightGBMs on uniform samples of n/50 = 22,672 rows give five rough answers. Each row's sensitivity is its worst share of the loss across them, plus 1 over n so every row stays reachable. Because we divide by the sum of losses, S must lie between 2 and 6, and a unit test enforces that. The histogram shows a long tail: a few rows are up to about 250 times more important than uniform. For trees there is no epsilon guarantee, so we call it sensitivity-motivated importance sampling.");
  const steps = [["Rough models", "5 LightGBMs on n/50 = 22,672 uniform rows (5 seeds). Roughness α_max = F(x̃)/opt = 2.45."],
                 ["Sensitivity", "s_i = max_t [ f_i(x̃_t) / F(P,w,x̃_t) + 1/n ],  n = 1,133,640. Total S = 2.47 (replication 2.50), inside [2, 6]."],
                 ["Sample and weight", "p_i = s_i / S,  w_i = 1 / (m p_i). Train the same model on the weighted coreset to get y*."]];
  steps.forEach(([h, b], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.45, 3.9, 1.85);
    circleNum(s, x + 0.2, 1.6, i + 1);
    text(s, h, x + 0.8, 1.62, 2.9, 0.42, { size: 16, bold: true, color: HEX.dark, valign: "middle" });
    text(s, b, x + 0.2, 2.15, 3.5, 1.1, { size: 13 });
  });
  figure(s, ASSET("hist_sensitivity_teal.png"), 0.6, 3.5, 8.0, 2.625, "Histogram of s_i / S, log x-axis");
  headed(s, 8.85, 3.5, 3.88, 1.35, "A long tail", "A few rows are up to about 250× more important than uniform (287× in the replication).");
  headed(s, 8.85, 5.0, 3.88, 1.35, "Ridge, for comparison", "S = 2.12, α_max = 1.01.");
  source(s, "results/endterm_run1_slopes_and_S.txt; report §5");
}

// ------------------------------------------------------------------ 6. coreset 2/3
{
  const s = contentSlide("The coreset closes the gap faster and stays closer to x*",
    "Plot 3 is the training gap the guarantee bounds; the coreset is lower at every mid size. Plot 4 does not go to zero, because its denominator is x*'s training loss: the full model itself has a ratio of 1.17. Both methods approach that floor, and the coreset approaches it faster. Trees have no parameters to compare, so Plot 5 uses the test-prediction vector, as the rubric allows. This part replicated on the untouched autumn-2014 window: the coreset is better on Plots 3 and 5 at all seven sizes.");
  figure(s, FIG("fig_plot345_lgbm.png"), 0.6, 1.4, 9.1, 2.375, "Plots 3, 4 and 5 for LightGBM");
  headed(s, 10.25, 1.4, 2.48, 3.95, "Slopes (log–log)", "Plot 3: −0.59 coreset vs −0.48 uniform.\n\nPlot 5: −0.19.\n\nRatio Plot 5 / Plot 3 = 0.33 (no guarantee for trees).", { size: 13 });
  const chips = [["Plot 3 · train gap", "0.373", "0.557"], ["Plot 4 · test gap", "1.38", "1.52"], ["Plot 5 · distance to x*", "0.0049", "0.0056"]];
  chips.forEach(([h, a, b], i) => {
    const x = 0.6 + i * 3.17;
    card(s, x, 5.62, 3.0, 0.92, { fill: "DCEFED" });
    text(s, h, x + 0.18, 5.67, 2.7, 0.3, { size: 12, color: HEX.grey });
    text(s, [{ text: a, options: { bold: true, color: HEX.teal } }, { text: "  vs  ", options: { color: HEX.grey, fontSize: 13 } }, { text: b, options: { bold: true, color: HEX.grey } }], x + 0.18, 5.97, 2.7, 0.5, { size: 20 });
  });
  text(s, "Fold 4, m = 50k, coreset vs uniform; Plot 4's floor is 1.17. Plots 3 and 5 replicated at all 7 sizes.", 0.6, 5.3, 9.4, 0.25, { size: 12, color: HEX.grey, italic: true });
  source(s, "report §5; results/endterm_run1_results.csv");
}

// ------------------------------------------------------------------ 7. coreset 3/3
{
  const s = contentSlide("Ridge confirms the theory; where sampling doesn't pay, we say so",
    "This is the check that our implementation is right, and the honest limit: for a cheap convex model the coreset build costs more than the full fit. For ridge the slope ratio of Plot 5 to Plot 3 is 0.66, close to the 0.5 that theory predicts. On fold 4 ridge's test error was the same for every method; on the replication window ridge was erratic (lambda fell to 1e-4; gaps up to 0.03), so we no longer say that sampling hardly matters for ridge. Building the coreset takes longer than fitting the full model on both windows.");
  figure(s, FIG("fig_plot345_ridge.png"), 0.6, 1.4, 7.6, 2.503, "Plots 3, 4 and 5 for ridge");
  headed(s, 8.45, 1.4, 4.28, 1.55, "Theory check (ridge)", "Slope ratio Plot 5 / Plot 3 = 0.66 (replication 0.46), against about 0.5 predicted (loss gap ε gives a parameter gap √ε).", { size: 12 });
  headed(s, 8.45, 3.1, 4.28, 1.55, "No saving for ridge", "Build 18.6 s is slower than the full fit (4.3 s). Fold 4: same test error for every method (0.159–0.166). Replication: erratic, gaps up to 0.03.", { fill: HEX.amberTint, line: "EBD3A8", headColor: HEX.amber, size: 12 });
  headed(s, 8.45, 4.8, 4.28, 1.4, "LightGBM at 2k rows", "The coreset ties uniform: min child 80 can't use the weights at that size.", { fill: HEX.amberTint, line: "EBD3A8", headColor: HEX.amber });
  darkBar(s, 0.6, 4.65, 7.6, 1.0, "Takeaway", "The theory holds where it applies; for a cheap convex model we would not sample at all.");
  source(s, "report §5; results/endterm_run1_slopes_and_S.txt");
}

// ------------------------------------------------------------------ 8. conclusion
{
  const s = contentSlide("A 50k coreset: +0.0048 RMSLE, 2.75× faster than the full fit",
    "4.4% of the rows, a third of the time, and the error rises by 0.0048 (fold 4). On fold 4 uniform at the same size was 0.0032 worse. We replicated the whole experiment on an untouched autumn-2014 window and it only partly held: the coreset again tracks the full model better and is 4.24 times faster at 50k, but at 50k it was 0.0008 worse than uniform and uniform at 100k beat it. So the coreset's accuracy edge over uniform is small and window-dependent. For ridge we would not sample at all.");
  const big = [["4.4%", "of the training rows\n(50,000 of 1,133,640)"], ["+0.0048", "test RMSLE\n(0.1022 → 0.1070)"],
               ["2.75×", "faster end to end\n(59.7 s → 21.6 s, build included)"], ["0.0032", "better than uniform at 50k\non fold 4 (replication: +0.0008)"]];
  big.forEach(([b, l], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.5, 2.9, 2.1, { fill: i === 3 ? "DCEFED" : HEX.tint });
    stat(s, x + 0.25, 1.68, 2.5, b, l, { size: 40 });
  });
  table(s, [["Metric", "Full model", "Coreset, m = 50k", "Change"],
            ["Test RMSLE", "0.1022", "0.1070", "+0.0048"],
            ["R² (log)", "0.9992", "above 0.998", "–"],
            ["End-to-end time", "59.7 s", "21.6 s", "2.75× faster"]], 0.6, 3.95, 7.6, [2.1, 1.7, 2.1, 1.7], { rowH: 0.44 });
  headed(s, 8.45, 3.95, 4.28, 1.15, "Against uniform", "Fold 4: uniform needed 2–4× the rows. Replication: no such gap.", { size: 12 });
  headed(s, 8.45, 5.25, 4.28, 1.15, "For ridge", "Don't sample: the full fit is already faster.");
  text(s, "Replicated on an untouched autumn-2014 window: the tracking-the-full-model results hold; the accuracy edge over uniform is mixed (see B4).", 0.6, 5.85, 7.6, 0.5, { size: 12, color: HEX.grey, italic: true });
  source(s, "report §10; results/endterm_run1_speedup.csv; test = retrospective test window (fold 4)");
}

// ------------------------------------------------------------------ 9. final model
pres.addSection({ title: "Beyond the rubric" }); currentSection = "Beyond the rubric";
{
  const s = contentSlide("Beyond the rubric: our final forecaster is the audited blend",
    "The coreset study kept one model fixed. This is the forecaster we submit. It averages, in log space, three tuned LightGBM seeds with TabPFN-TS, a pretrained model that reads each hub's recent history; the weights are 0.8 and 0.2. Our EDA supports weekday-promotion interactions, which the trees already represent. On the same May-to-June window its RMSLE is 0.0999, against 0.1022 for the full coreset-study model, and its mean over four development folds is 0.1129. These are development results: we picked this recipe among about 125 variants on the same folds, and May to June is also a development fold. We report no score for the forecast window. If asked: retraining its trees on every origin, the production way, gives 0.1119 on the four-fold mean.");
  card(s, 0.6, 1.45, 6.1, 2.35);
  text(s, "The final-model equation  (z = log(1 + ŷ), closed days = 0)", 0.8, 1.55, 5.8, 0.34, { size: 13, bold: true, color: HEX.dark });
  const eq = (parts, y, size = 17) => text(s, parts, 0.8, y, 5.8, 0.42, { size });
  eq([{ text: "z", options: { italic: true } }, { text: "final", options: { subscript: true } }, { text: " = 0.8 · avg(3 seeds of tuned LightGBM) + 0.2 · TabPFN-TS" }], 2.05, 16);
  eq([{ text: "TabPFN-TS = equal log mix of its 365-day and 730-day contexts" }], 2.65, 14);
  text(s, "Frozen 26 Nov 2026; forecast file final/submission_final.csv.", 0.8, 3.2, 5.8, 0.35, { size: 12, color: HEX.grey, italic: true });
  // shares as a 100% bar
  const shares = [[0.80, "tuned LightGBM, 3 seeds", HEX.teal], [0.10, "TabPFN-TS 365 d", "6BC0BB"], [0.10, "TabPFN-TS 730 d", HEX.dark]];
  let bx = 0.6;
  shares.forEach(([f, l, c]) => {
    const w = 6.1 * f - 0.03;
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: 3.98, w, h: 0.48, fill: { color: c }, line: { color: c }, objectName: name("share") });
    text(s, `${Math.round(f * 100)}%`, bx, 3.98, w, 0.48, { size: 13, bold: true, color: HEX.white, align: "center", valign: "middle" });
    bx += 6.1 * f;
  });
  const keyX = [0.6, 2.75, 4.45];
  shares.forEach(([f, l, c], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: keyX[i], y: 4.62, w: 0.16, h: 0.16, fill: { color: c }, line: { color: c }, objectName: name("key") });
    text(s, l, keyX[i] + 0.22, 4.55, 1.7, 0.3, { size: 11, color: HEX.grey });
  });
  headed(s, 0.6, 5.05, 6.1, 1.45, "What supports it", "Midterm: promotion lift 60% Mon vs 22% Fri. In the trees, hub × weekday × promotion profiles carry 46% of split gain.", { size: 13 });
  table(s, [["Model", "9 May–19 Jun", "Mean, folds 1–4"],
            ["Track A: full cs02", "0.1022", "–"],
            ["Track A: 50k coreset", "0.1070", "–"],
            ["Final: audited blend", "0.0999", "0.1129"],
            ["Same, trees retrained*", "0.0974", "0.1119"]], 6.95, 1.45, 5.78, [2.5, 1.6, 1.68], { highlight: 2, rowH: 0.46 });
  text(s, "*on every origin (the production way): a rescore. The row above is the frozen forecast.", 6.95, 3.82, 5.78, 0.3, { size: 11, color: HEX.grey, italic: true });
  card(s, 6.95, 4.25, 5.78, 1.3, { fill: HEX.amberTint, line: "EBD3A8" });
  text(s, "Development results. The recipe was the best of about 125 variants scored on these folds, and 9 May–19 Jun is also development fold 4 (report §6).", 7.15, 4.32, 5.4, 1.15, { size: 12, color: HEX.amber, valign: "middle" });
  text(s, "Compare within a column: the first is one window, the second a four-fold average.", 6.95, 5.7, 5.78, 0.5, { size: 12, color: HEX.grey, italic: true });
  source(s, "results/b50_fold_scores.csv (audited); protocol_check/prodprotocol_fold_scores.csv; results/endterm_run1_results.csv; report §6");
}

// ------------------------------------------------------------------ backup
pres.addSection({ title: "Backup" }); currentSection = "Backup";
{
  const s = pres.addSlide({ masterName: "COVER", sectionTitle: "Backup" });
  s.addText("Backup slides", { placeholder: "title" });
  text(s, "B1 Fold-4 check  ·  B2 B50 (exploratory, not submitted)  ·  B3 What we tried  ·  B4 Replication", 0.7, 2.2, 11.0, 0.4, { size: 16, color: HEX.white });
}
{
  const s = contentSlide("B1 · Without fold 4, no decision changes",
    "Fold 4 is Track A's retrospective test window: it was also a development fold. Its scores were part of earlier recipe decisions, so we re-took every decision without fold 4. None changes. Track A's rounds, ridge lambda, sensitivities and column choice used training data only. We still call 0.1022 a development-fold result, not an untouched holdout. Track A compares sampling methods under one fixed model. The untouched-window replication (B4) used the same code and settings on test labels 4 Oct to 14 Nov 2014 (39,270 rows, 935 hubs), with 0 days of overlap with every development fold and holdout; 20 of 24 pre-registered criteria and 5 of 7 headline criteria passed, and the coreset's edge over uniform at 25k and 50k did not replicate.", "B1");
  table(s, [["Decision", "Rule", "With fold 4", "Without fold 4", "Same?"],
            ["x* recipe: cs02 over base", "folds 2–4", "adopt, gain 0.0093", "adopt, gain 0.0119", "Yes"],
            ["hp17 alone", "gate", "fail, gain 0.0019", "fail, gain 0.0025", "Yes"],
            ["hp17 + TabPFN-TS, w = 0.2", "gate", "pass, gain 0.0045", "pass, gain 0.0050", "Yes"],
            ["TabPFN-TS weight", "keep 0.2 unless a rival wins by > noise", "0.2 (best rival +0.0007)", "0.2 (best rival +0.0006)", "Yes"]],
        0.6, 1.5, 12.13, [3.2, 3.0, 2.3, 2.6, 1.03], { rowH: 0.55, size: 13 });
  text(s, "This check covers Track A and the audited blend (the final model). It does not cover R1's design history (see B2).", 0.6, 4.6, 12, 0.4, { size: 13, color: HEX.grey, italic: true });
  source(s, "results/leakage_check_without_fold4.csv");
}
{
  const s = contentSlide("B2 · Exploratory, not submitted: B50 fold by fold",
    "B50 is an equal log blend of the audited blend and R1, a second model whose recipe came from our own study of the public Rossmann data. That study scored a feature comparison on 20 Jun to 31 Jul 2015, our forecast window, and used validation windows that overlap our development folds. Retraining R1 on project data cannot remove that, so B50's scores are not independently validated and B50 is not the submitted model. We do not present 5.3% as an improvement. The table is like for like: the audited trees are retrained on every origin, as R1's are, so its audited column is the 0.1119 rescore, not the as-frozen 0.1129.", "B2");
  card(s, 0.6, 1.4, 12.13, 0.7, { fill: HEX.amberTint, line: "EBD3A8" });
  text(s, "Exploratory research: R1's design was partly chosen using public sales from the forecast window and development folds. Not independently validated. Not the submitted model.", 0.8, 1.4, 11.7, 0.7, { size: 14, bold: true, color: HEX.amber, valign: "middle" });
  table(s, [["Fold", "Audited (rescore)", "R1", "B50"],
            ["1: Jan–Feb 2015", "0.1326", "0.1178", "0.1223"],
            ["2: Feb–Mar 2015", "0.1135", "0.1092", "0.1089"],
            ["3: Mar–May 2015", "0.1039", "0.0959", "0.0985"],
            ["4: May–Jun 2015", "0.0974", "0.0932", "0.0942"],
            ["Mean, folds 1–4", "0.1119", "0.1040", "0.1060"],
            ["5: summer 2014", "0.1727", "0.1687", "0.1697"]], 0.6, 2.35, 6.6, [2.3, 1.7, 1.3, 1.3], { rowH: 0.48 });
  headed(s, 7.45, 2.35, 5.28, 2.0, "Why it is not the final model", "R1's recipe was chosen using sales from 20 Jun–31 Jul 2015 and from our development folds. Retraining on project data cannot remove that.");
  headed(s, 7.45, 4.5, 5.28, 1.75, "What the numbers are", "A record of exploratory forecasts. We do not present 0.1119 → 0.1060 (5.3%) as an improvement.");
  source(s, "protocol_check/README.md, prodprotocol_fold_scores.csv; docs/B50_PROVENANCE.md");
}
{
  const s = contentSlide("B3 · What we tried: what we kept, and the honest failures",
    "About 125 variants were scored on the same folds, so every best result carries some selection luck. The gate needed a mean gain of at least 0.0024 on folds 2 to 4, twice the seed-to-seed noise of 0.0012.", "B3");
  headed(s, 0.6, 1.5, 5.9, 4.9, "What we kept", "Feature fraction 0.2 + row bagging: 0.1312 → 0.1190\n\nSeed averaging in log space: −0.0017\n\nTuned hp17 trees: +0.0019 alone, below the gate; kept inside the blend\n\nhp17 + TabPFN-TS at weight 0.2: +0.0045 over cs02, passed the gate", { size: 14 });
  headed(s, 6.75, 1.5, 5.98, 4.9, "Tried and not adopted", "Targets: level, offset, recency weights, Tweedie, calibration\n\nModels: CatBoost, 3-model blend, NNLS weights, MLP embeddings, Chronos-2, TiDE, NHITS\n\nStructure: horizon-block models, per-format models, dense origins, regime experts, hurdle model\n\nSearches: 80 Optuna trials +0.0004; 5 finalists +0.0001 to +0.0007 (below the 0.0012 noise)", { fill: "F6F6F6", line: "E2E2E2", headColor: HEX.grey, size: 13 });
  source(s, "results/experiment_ledger.md; results/hp_search_20configs.csv; results/g6c_pooled_80_trials.csv");
}

{
  const s = contentSlide("B4 · Replication on an untouched window: partly replicates",
    "Plan and 24 pass/fail criteria were committed before scoring. Window: test labels 4 Oct to 14 Nov 2014, 39,270 rows, 935 hubs, 0 days of overlap with every development fold, tuning holdout and the Track A holdout. Training: 21 origins, 820,474 rows (shorter and older than the main run's 29 origins). Same code, settings, sizes and 5 repeats; new seed 20261209; rounds 844 and ridge lambda 0.0001 re-tuned on its own training-only holdout. Result: 20 of 24 criteria pass, 5 of 7 headline criteria. Replicated: Plots 3 and 5 at all seven sizes, S 2.50 to 2.53 (ridge 2.24 to 2.26), all eight slopes negative, importance columns beat random at every k, 50k coreset 5.6% above the full model, 4.24 times faster. Did not replicate: coreset minus uniform is +0.0005 at 25k and +0.0008 at 50k (fold 4: -0.0024, -0.0032); uniform at 100k (0.0967) beats the 50k coreset (0.0984); ridge medians 0.140 to 0.255 against 0.1493 (lambda at the grid edge, a possible cause). Strength: mean gain over 5k to 100k is -0.0008 against -0.0028 on fold 4; bands overlap at every size; only 5k has an uncorrected permutation p below 0.05. Limits: one window, five repeats, retrospective; weighted LightGBM refits are not bit-repeatable (up to 0.00065 RMSLE on a single fit). Disclosure: the earlier R1 design study used a validation window (18 Sep to 4 Nov 2014) covering the first 32 days of this window; it chose nothing in Track A, but the window must not be used to score B50.", "B4");
  figure(s, FIG("trackA_rep_vs_fold4_coreset_minus_uniform.png"), 0.6, 1.4, 7.4, 2.411660777, "Coreset minus uniform, fold 4 and the replication");
  darkBar(s, 0.6, 4.55, 7.4, 0.85, "Result", "20 of 24 pre-registered criteria pass; 5 of 7 headline criteria.");
  headed(s, 0.6, 5.55, 7.4, 1.0, "Strength of the edge", "Mean gain over 5k–100k: −0.0008 (fold 4: −0.0028). Bands overlap; only 5k has p < 0.05.", { size: 12 });
  headed(s, 8.25, 1.4, 4.48, 2.5, "Replicated", "Plots 3 and 5 at all 7 sizes; S 2.50–2.53; 8 of 8 slopes negative; importance columns beat random; 50k coreset 5.6% above full, 4.24× faster.", { size: 12 });
  headed(s, 8.25, 4.05, 4.48, 2.5, "Did not replicate", "Coreset vs uniform at 25k and 50k (+0.0005, +0.0008); uniform at 100k beats the 50k coreset; ridge far more sensitive to the method (λ = 1e-4).", { fill: HEX.amberTint, line: "EBD3A8", headColor: HEX.amber, size: 12 });
  source(s, "results/trackA_replication_2014autumn/; docs/TRACKA_REPLICATION_RESULTS.md");
}

// ------------------------------------------------------------------ write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
