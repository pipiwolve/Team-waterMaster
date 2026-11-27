// Team waterMaster - 10-slide deck built on the project's own figure set (figures/final, fig01-fig11).
// DSC5001 Statistical Machine Learning I.
// Build from the project root:  python scripts/final_figures.py   then   node scripts/build_final_deck.js
// Needs Node.js with pptxgenjs (npm install pptxgenjs). Speaker notes: presentation/notes_source.json.
const pptxgen = require('pptxgenjs');
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const FIG = (f) => path.join(ROOT, 'figures', 'final', f);
const OUT = path.join(ROOT, 'presentation', 'Team-waterMaster-PPT.pptx');
const NOTES = JSON.parse(fs.readFileSync(path.join(ROOT, 'presentation', 'notes_source.json'), 'utf8'));
const note = (k) => `[Slide ${k + 1} · about ${NOTES.seconds[k]} s]\n` + NOTES.en[k];
let applyTheme = null; // optional helper that writes THEME colours into the theme part
try { if (process.env.PPTX_APPLY_THEME) ({ applyTheme } = require(process.env.PPTX_APPLY_THEME)); } catch (e) { applyTheme = null; }

const THEME = {
  name: 'waterMaster', headFontFace: 'Arial', bodyFontFace: 'Arial',
  colors: { dk1: '1F2933', lt1: 'FFFFFF', dk2: '13293D', lt2: 'EEF2F5', accent1: '1B7F79', accent2: 'E07A2F',
    accent3: '6B7A8F', accent4: 'A7D3CF', accent5: 'F4C7A1', accent6: '3D5A80', hlink: '1B7F79', folHlink: '6B7A8F' },
};
const NAVY = '13293D', INK = '1F2933', TEAL = '1B7F79', ORANGE = 'E07A2F', SLATE = '6B7A8F', LIGHT = 'EEF2F5',
  PALE_TEAL = 'A7D3CF', MUTED = '4A5563', NAVY2 = '1E3A52', PEACH = 'FDEBDD', LINE = 'D5DCE3';
const FONT = 'Arial';

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = 'Predicting Used-Car Prices - Team waterMaster';
pres.author = 'Team waterMaster';
pres.subject = 'DSC5001 Statistical Machine Learning I';

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({ title: 'TITLE_DARK', background: { color: NAVY }, objects: [] });
pres.defineSlideMaster({
  title: 'CONTENT', background: { color: 'FFFFFF' },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.58, w: 12.1, h: 0.7, fontSize: 28, bold: true,
      color: NAVY, fontFace: FONT, valign: 'top', align: 'left', margin: 0 }, text: '' } },
    { text: { text: 'DSC5001  ·  Team waterMaster  ·  Used-car price prediction',
      options: { x: 0.6, y: 7.05, w: 8, h: 0.28, fontSize: 10, color: SLATE, fontFace: FONT, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.28, fontSize: 10, color: SLATE, fontFace: FONT, align: 'right' },
});
pres.defineSlideMaster({
  title: 'CLOSING_DARK', background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.58, w: 12.1, h: 0.7, fontSize: 28, bold: true,
      color: 'FFFFFF', fontFace: FONT, valign: 'top', align: 'left', margin: 0 }, text: '' } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.28, fontSize: 10, color: PALE_TEAL, fontFace: FONT, align: 'right' },
});

// ---------------------------------------------------------------- helpers
const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: FONT, margin: 0, color: INK }, o));
const kicker = (s, text, color = TEAL) => T(s, text, { x: 0.6, y: 0.28, w: 10, h: 0.26, fontSize: 12, bold: true, color, charSpacing: 1.5, objectName: 'Kicker' });
const label = (s, text, x, y, w, color = NAVY) => T(s, text, { x, y, w, h: 0.3, fontSize: 13, bold: true, color, objectName: 'Section label' });
const caption = (s, text, x, y, w, h = 0.3) => T(s, text, { x, y, w, h, fontSize: 10.5, color: SLATE, objectName: 'Caption' });
const card = (s, x, y, w, h, fill = LIGHT) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: 'Card' });
// place a PNG inside a box keeping its aspect ratio; returns the placed rectangle
function fig(s, file, x, y, maxW, maxH, alt, align = 'left') {
  const b = fs.readFileSync(FIG(file)); const w = b.readUInt32BE(16), h = b.readUInt32BE(20);
  let W = maxW, H = maxW * h / w; if (H > maxH) { H = maxH; W = maxH * w / h; }
  const X = align === 'center' ? x + (maxW - W) / 2 : x;
  s.addImage({ path: FIG(file), x: X, y, w: W, h: H, altText: alt, objectName: file.replace('.png', '') });
  return { x: X, y, w: W, h: H };
}
// figure tag shown above each chart: "Fig. 2 · Horizontal bar chart"
const figTag = (s, text, x, y, w) => T(s, text, { x, y, w, h: 0.26, fontSize: 10.5, bold: true, color: TEAL, charSpacing: 0.5, objectName: 'Figure tag' });
// bullet list where each item is [boldLead, rest]
function bullets(s, items, x, y, w, h, size = 13, color = INK) {
  const runs = [];
  items.forEach(([lead, rest], i) => {
    runs.push({ text: lead, options: { bold: true, bullet: true, color } });
    runs.push({ text: rest, options: { color, breakLine: i < items.length - 1 } });
  });
  T(s, runs, { x, y, w, h, fontSize: size, paraSpaceAfter: 5, valign: 'top', objectName: 'Findings' });
}
function stat(s, x, y, w, h, big, text, c = TEAL, fill = LIGHT, bigSize = 24) {
  card(s, x, y, w, h, fill);
  T(s, big, { x: x + 0.2, y: y + 0.1, w: w - 0.4, h: 0.48, fontSize: bigSize, bold: true, color: c, objectName: 'Stat value' });
  T(s, text, { x: x + 0.2, y: y + 0.58, w: w - 0.4, h: h - 0.66, fontSize: 11.5, color: INK, valign: 'top', objectName: 'Stat label' });
}
function strip(s, text, y = 6.45) {
  card(s, 0.6, y, 12.1, 0.5, LIGHT);
  T(s, text, { x: 0.8, y, w: 11.7, h: 0.5, fontSize: 12.5, color: INK, valign: 'middle', objectName: 'Takeaway' });
}
const tbl = (s, rows, o) => s.addTable(rows, Object.assign({ fontFace: FONT, fontSize: 11, color: INK, border: { type: 'solid', pt: 0.75, color: LINE }, valign: 'middle', margin: [0.03, 0.06, 0.03, 0.06] }, o));
const H = (t, align = 'left') => ({ text: t, options: { bold: true, color: 'FFFFFF', fill: { color: NAVY }, align } });
const C = (t, o = {}) => ({ text: t, options: o });
const HL = { bold: true, color: ORANGE, fill: { color: PEACH } };

// =====================================================================
// 1. Title
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'TITLE_DARK' });
  T(s, 'DSC5001 Statistical Machine Learning I', { x: 0.7, y: 0.65, w: 8, h: 0.4, fontSize: 16, bold: true, color: PALE_TEAL, charSpacing: 1 });
  T(s, 'Predicting Used-Car Prices', { x: 0.7, y: 1.2, w: 8.3, h: 0.9, fontSize: 42, bold: true, color: 'FFFFFF' });
  T(s, 'Accuracy, feature value and uncertainty from 150,000 listings', { x: 0.7, y: 2.1, w: 8.0, h: 0.45, fontSize: 18, color: 'D5DCE3' });
  T(s, [
    { text: 'RQ1  ', options: { bold: true, color: PALE_TEAL } }, { text: 'What do vehicle, context and anonymous features add?', options: { color: 'E3E8ED', breakLine: true } },
    { text: 'RQ2  ', options: { bold: true, color: PALE_TEAL } }, { text: 'How much do flexible models gain over the baselines, and why?', options: { color: 'E3E8ED', breakLine: true } },
    { text: 'RQ3  ', options: { bold: true, color: PALE_TEAL } }, { text: 'Where do the better models still fail, and how uncertain are they?', options: { color: 'E3E8ED' } },
  ], { x: 0.7, y: 2.75, w: 8.2, h: 1.1, fontSize: 14, paraSpaceAfter: 4, valign: 'top' });

  T(s, 'TEAM WATERMASTER', { x: 0.7, y: 4.25, w: 6, h: 0.3, fontSize: 12, bold: true, color: PALE_TEAL, charSpacing: 1.5 });
  [['Yi Zheng', '60901579'], ['Wei Bingqing', '60961670'], ['JIANG Jianing', '60694410'], ['CHEN Pengjian', '60214097']].forEach(([n, uid], i) => {
    const x = 0.7 + (i % 2) * 3.6, y = 4.65 + Math.floor(i / 2) * 0.8;
    T(s, n, { x, y, w: 3.4, h: 0.36, fontSize: 18, bold: true, color: 'FFFFFF' });
    T(s, 'UID ' + uid, { x, y: y + 0.36, w: 3.4, h: 0.3, fontSize: 14, color: 'C9D1DA' });
  });
  T(s, 'Date: 27 November 2026', { x: 0.7, y: 6.45, w: 6, h: 0.35, fontSize: 14, color: 'C9D1DA' });

  [['1,223', 'RMSE on 30,000 held-out cars (−46% vs KNN baseline)', 'F4A261'], ['552', 'Mean absolute error (MAE) per car', PALE_TEAL],
   ['90.1%', 'of true prices fall inside our 90% prediction intervals', PALE_TEAL]].forEach(([b, l, c], i) => {
    const y = 1.2 + i * 1.8;
    card(s, 9.3, y, 3.4, 1.55, NAVY2);
    T(s, b, { x: 9.55, y: y + 0.18, w: 2.9, h: 0.62, fontSize: 32, bold: true, color: c });
    T(s, l, { x: 9.55, y: y + 0.82, w: 2.9, h: 0.62, fontSize: 12.5, color: 'E3E8ED', valign: 'top' });
  });
  s.addNotes(note(0));
}

// =====================================================================
// 2. Data and evaluation design - Fig. 1 histogram
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'DATA & EVALUATION DESIGN');
  s.addText('150,000 labelled listings, split once before any modelling', { placeholder: 'title' });
  figTag(s, 'FIG. 1 · HISTOGRAM — listing price of the 90,000 training cars', 0.6, 1.5, 7.2);
  const r = fig(s, 'fig01_price_histogram.png', 0.6, 1.82, 7.1, 3.45, 'Histogram of listing price on a log scale');
  label(s, 'Data audit: anomalies kept and flagged, not deleted', 0.6, r.y + r.h + 0.15, 7.1);
  const aud = [['24,324', 'damage code "−" (not reported)'], ['12,829', 'power recorded as 0'], ['11,347', 'registration month "00"'], ['143', 'power above 600 (capped)']];
  aud.forEach(([n, t], i) => {
    const x = 0.6 + i * 1.8, y = r.y + r.h + 0.52;
    card(s, x, y, 1.68, 0.95, LIGHT);
    T(s, n, { x: x + 0.12, y: y + 0.08, w: 1.45, h: 0.36, fontSize: 17, bold: true, color: TEAL });
    T(s, t, { x: x + 0.12, y: y + 0.45, w: 1.48, h: 0.46, fontSize: 10.5, color: INK, valign: 'top' });
  });

  label(s, 'One fixed split (seed 20261026)', 8.1, 1.5, 4.6);
  const X0 = 8.1, W = 4.6, Y = 1.9, HH = 0.58;
  let x = X0;
  [[90000, 'Training +\n5-fold CV', TEAL], [30000, 'Interval\ncalibration', SLATE], [30000, 'Final\nbenchmark', ORANGE]].forEach(([n, lab, c]) => {
    const w = W * n / 150000;
    s.addShape(pres.shapes.RECTANGLE, { x, y: Y, w: w - 0.04, h: HH, fill: { color: c }, line: { color: c }, objectName: 'Split block' });
    T(s, n.toLocaleString('en-US'), { x, y: Y, w: w - 0.04, h: HH, fontSize: 14, bold: true, color: 'FFFFFF', align: 'center', valign: 'middle' });
    T(s, lab, { x, y: Y + HH + 0.06, w: w - 0.04, h: 0.42, fontSize: 10.5, color: INK, align: 'center', valign: 'top' });
    x += w;
  });
  label(s, 'What we found', 8.1, 3.15, 4.6);
  bullets(s, [
    ['Long right tail: ', 'prices run from 11 to 99,999; raw skewness 3.40 drops to −0.27 after log(1 + price), so both targets are compared.'],
    ['No label leakage: ', 'target encoders and early stopping are fitted inside training folds only.'],
    ['Unlabelled tests: ', 'sets A and B (100,000 cars) receive predictions only, never a score.'],
  ], 8.1, 3.5, 4.6, 2.2, 12.5);
  card(s, 8.1, 5.75, 4.6, 0.95, PEACH);
  T(s, [{ text: 'Caveat  ', options: { bold: true, color: ORANGE } }, { text: 'The benchmark was viewed in earlier project rounds, so it is an internal test, not a blind one.' }],
    { x: 8.3, y: 5.8, w: 4.25, h: 0.85, fontSize: 12, color: INK, valign: 'middle' });
  s.addNotes(note(1));
}

// =====================================================================
// 3. RQ2 model comparison - Fig. 2 bar chart
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'RQ2 · MODEL COMPARISON');
  s.addText('LightGBM beats every linear and nearest-neighbour baseline', { placeholder: 'title' });
  figTag(s, 'FIG. 2 · HORIZONTAL BAR CHART — benchmark RMSE of ten candidate models', 0.6, 1.5, 8.3);
  const r = fig(s, 'fig02_model_rmse_bar.png', 0.6, 1.82, 8.2, 3.45, 'Horizontal bar chart of benchmark RMSE by model');
  tbl(s, [
    [H('Model'), H('5-fold CV RMSE (mean ± SD)', 'right'), H('Benchmark RMSE', 'right'), H('Benchmark MAE', 'right')],
    [C('LightGBM · raw price · all features', HL), C('1,271 ± 62', Object.assign({ align: 'right' }, HL)), C('1,223', Object.assign({ align: 'right' }, HL)), C('552', Object.assign({ align: 'right' }, HL))],
    [C('LightGBM · log price · all features'), C('1,409 ± 77', { align: 'right' }), C('1,306', { align: 'right' }), C('580', { align: 'right' })],
    [C('Spline regression · log price'), C('1,962 ± 61', { align: 'right' }), C('1,893', { align: 'right' }), C('901', { align: 'right' })],
    [C('KNN, k = 5 · original baseline'), C('not re-tuned', { align: 'right', color: SLATE }), C('2,255', { align: 'right' }), C('1,041', { align: 'right' })],
  ], { x: 0.6, y: r.y + r.h + 0.15, w: 8.2, colW: [3.5, 1.9, 1.4, 1.4], rowH: 0.27 });

  stat(s, 9.2, 1.55, 3.5, 1.2, '1,223', 'RMSE of the selected model, 1,032 lower than KNN (95% CI −1,137 to −923)', ORANGE);
  stat(s, 9.2, 2.88, 3.5, 1.05, '0.973', 'R² on the original price scale', TEAL);
  label(s, 'How the winner was chosen', 9.2, 4.1, 3.5);
  bullets(s, [
    ['Frozen rule: ', 'lowest 5-fold CV RMSE on training data, fixed before the benchmark was scored.'],
    ['Same yardstick: ', 'every model is scored on the same 30,000 cars in original price units.'],
    ['Grey bars ', 'are the proposal baselines, refitted with their original settings.'],
  ], 9.2, 4.45, 3.5, 2.4, 12);
  s.addNotes(note(2));
}

// =====================================================================
// 4. RQ1 feature value - Fig. 3 doughnut + removal table
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'RQ1 · FEATURE VALUE');
  s.addText('Anonymous v-features carry most of the predictive signal', { placeholder: 'title' });
  figTag(s, 'FIG. 3 · DOUGHNUT CHART — share of mean |SHAP| by feature group', 0.6, 1.5, 6.6);
  const r = fig(s, 'fig03_shap_share_doughnut.png', 0.6, 1.85, 6.5, 3.3, 'Doughnut chart of SHAP share by feature group');
  label(s, 'Strongest single inputs', 0.6, r.y + r.h + 0.2, 6.5);
  bullets(s, [
    ['v_0, v_0 × v_3, v_3 ', 'lead the attribution; the next are car model, kilometres driven and age in days.'],
    ['Target-encoded price statistics ', 'take only 3.6%: they overlap with what the v-features already carry.'],
  ], 0.6, r.y + r.h + 0.55, 6.5, 1.3, 12.5);

  figTag(s, 'REMOVAL TEST — benchmark RMSE when a block is dropped', 7.5, 1.5, 5.2);
  const sub = (a, b, c = INK) => C([{ text: a, options: { bold: true, fontSize: 17, color: c, breakLine: true } }, { text: b, options: { fontSize: 10, color: MUTED } }], { align: 'center' });
  tbl(s, [
    [C('', { fill: { color: 'FFFFFF' } }), H('With target encoding', 'center'), H('Without target encoding', 'center')],
    [C('With v-features', { bold: true, color: NAVY, fill: { color: LIGHT } }), Object.assign(sub('1,223', 'full model', ORANGE), { options: { align: 'center', fill: { color: PEACH } } }), sub('1,232', '+8 (95% CI −6 to +23)')],
    [C('Without v-features', { bold: true, color: NAVY, fill: { color: LIGHT } }), sub('2,282', '+1,059 (95% CI +940 to +1,198)'), sub('2,252', '+1,029 (95% CI +916 to +1,179)')],
  ], { x: 7.5, y: 1.85, w: 5.2, colW: [1.3, 1.95, 1.95], rowH: [0.5, 0.9, 0.9], fontSize: 12 });
  label(s, 'What we found', 7.5, 4.4, 5.2);
  bullets(s, [
    ['v-features are essential: ', 'removing them nearly doubles RMSE, with a tight bootstrap interval.'],
    ['Target encoding is not: ', 'its +8 effect has an interval that includes zero.'],
    ['Not additive: ', 'removing both (2,252) is not the sum of the single removals.'],
  ], 7.5, 4.75, 5.2, 1.65, 12.5);
  caption(s, 'Same 90,000 rows and 1,086 trees in every cell; 600 paired bootstraps. SHAP is attribution, not causal effect.', 7.5, 6.45, 5.2, 0.45);
  s.addNotes(note(3));
}

// =====================================================================
// 5. RQ2 sources of gain - Fig. 4 waterfall + Fig. 8 line
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'RQ2 · WHERE THE GAIN COMES FROM');
  s.addText('A better algorithm helps most, and more data still pays off', { placeholder: 'title' });
  figTag(s, 'FIG. 4 · WATERFALL — one change at a time', 0.6, 1.5, 6);
  const a = fig(s, 'fig04_rmse_waterfall.png', 0.6, 1.82, 6.0, 3.25, 'Waterfall chart of RMSE changes');
  figTag(s, 'FIG. 8 · LINE CHART — learning curve over 3 seeds', 6.85, 1.5, 5.9);
  const b = fig(s, 'fig08_learning_curve_line.png', 6.85, 1.82, 5.85, 3.25, 'Line chart of validation RMSE versus training size');
  const yy = Math.max(a.y + a.h, b.y + b.h) + 0.12;
  bullets(s, [
    ['Algorithm: −32.8%. ', 'Same 20,000 cars and 19 inputs; KNN 2,255 → LightGBM 1,515.'],
    ['Then data −11.4% and features −8.9%, ', 'reaching 1,223. Order matters, so the steps are not unique shares.'],
  ], 0.6, yy, 6.0, 1.15, 12.5);
  bullets(s, [
    ['Ridge plateaus ', 'at about 2,090 after 10,000 cars: it has run out of capacity.'],
    ['LightGBM keeps improving, ', '2,627 → 1,265 from 1k to 72k cars; seed range shrinks as data grows.'],
  ], 6.85, yy, 5.85, 1.15, 12.5);
  strip(s, 'Take-away: flexible trees win on the same data, and the learning curve says more labelled listings would still lower the error.');
  s.addNotes(note(4));
}

// =====================================================================
// 6. RQ3 failure modes - Fig. 5 grouped column
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'RQ3 · WHERE MODELS FAIL');
  s.addText('Cheap cars carry the largest relative errors', { placeholder: 'title' });
  figTag(s, 'FIG. 5 · GROUPED COLUMN CHART — median % error by true-price quartile', 0.6, 1.5, 7.4);
  const r = fig(s, 'fig05_error_by_price_quartile.png', 0.6, 1.82, 7.2, 3.4, 'Grouped column chart of median percentage error by price quartile');
  tbl(s, [
    [H('Selected model'), H('Q1 cheapest', 'right'), H('Q2', 'right'), H('Q3', 'right'), H('Q4 most expensive', 'right')],
    [C('Cars (n)'), C('7,587', { align: 'right' }), C('7,404', { align: 'right' }), C('7,535', { align: 'right' }), C('7,474', { align: 'right' })],
    [C('Mean absolute error'), C('187', { align: 'right' }), C('307', { align: 'right' }), C('547', { align: 'right' }), C('1,170', { align: 'right' })],
    [C('Median % error', { bold: true }), C('11.45%', Object.assign({ align: 'right' }, HL)), C('6.88%', { align: 'right' }), C('5.37%', { align: 'right' }), C('4.18%', { align: 'right' })],
  ], { x: 0.6, y: r.y + r.h + 0.15, w: 7.2, colW: [2.0, 1.3, 1.2, 1.2, 1.5], rowH: 0.28 });

  stat(s, 8.2, 1.55, 4.5, 1.15, '11.4% vs 4.2%', 'Cheapest vs most expensive quartile: absolute errors grow with price, relative errors shrink', ORANGE);
  stat(s, 8.2, 2.82, 4.5, 1.15, '5.2%', 'Log-price model on the cheapest cars, but its overall RMSE rises to 1,306: a real trade-off', TEAL);
  stat(s, 8.2, 4.09, 4.5, 1.15, '3.8% vs 9.0%', 'Same pattern by age: cars ≤ 3 years vs > 15 years old (median % error)', NAVY);
  stat(s, 8.2, 5.36, 4.5, 1.15, '+1.4%', 'RMSE when testing on the 8 latest listing days vs a matched random split: short-term check only', SLATE);
  s.addNotes(note(5));
}

// =====================================================================
// 7. RQ3 uncertainty - Fig. 11 dumbbell + method table
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'RQ3 · PREDICTION UNCERTAINTY');
  s.addText('90% intervals hit the target overall, less evenly by group', { placeholder: 'title' });
  figTag(s, 'FOUR WAYS TO BUILD A 90% INTERVAL (benchmark)', 0.6, 1.5, 5.6);
  const R = (a, b, c, hl) => [C(a, hl ? HL : {}), C(b, Object.assign({ align: 'right' }, hl ? HL : {})), C(c, Object.assign({ align: 'right' }, hl ? HL : {}))];
  tbl(s, [
    [H('Method'), H('Coverage', 'right'), H('Median width', 'right')],
    R('Absolute conformal', '89.7%', '2,684'), R('Log-scale conformal', '89.8%', '2,451'),
    R('Quantile regression, uncalibrated', '80.6%', '1,024'), R('CQR (selected)', '90.1%', '1,258', true),
  ], { x: 0.6, y: 1.82, w: 5.6, colW: [3.1, 1.15, 1.35], rowH: 0.34, fontSize: 12 });
  T(s, [{ text: 'CQR = conformalized quantile regression: ', options: { bold: true } },
    { text: '5% and 95% quantile models on log price, widened by one correction learned on the 30,000 calibration cars.' }],
    { x: 0.6, y: 3.65, w: 5.6, h: 0.75, fontSize: 12, valign: 'top' });
  figTag(s, 'GROUP-WISE CALIBRATION: OVERALL EFFECT', 0.6, 4.45, 5.6);
  tbl(s, [
    [H('Benchmark (30,000 cars)'), H('Coverage', 'right'), H('Mean width', 'right'), H('Interval score', 'right')],
    [C('Global CQR (final model)', HL), C('90.08%', Object.assign({ align: 'right' }, HL)), C('2,389', Object.assign({ align: 'right' }, HL)), C('3,283', Object.assign({ align: 'right' }, HL))],
    [C('Group-wise CQR'), C('90.02%', { align: 'right' }), C('2,410', { align: 'right' }), C('3,278', { align: 'right' })],
  ], { x: 0.6, y: 4.77, w: 5.6, colW: [2.3, 1.0, 1.1, 1.2], rowH: 0.32, fontSize: 11.5 });
  caption(s, 'Interval score = width + 20 × distance outside the interval; lower is better.', 0.6, 5.85, 5.6, 0.3);

  figTag(s, 'FIG. 11 · DUMBBELL CHART — coverage by predicted-price group', 6.6, 1.5, 6.1);
  fig(s, 'fig11_interval_coverage_dumbbell.png', 6.6, 1.82, 6.1, 4.15, 'Dumbbell chart of coverage by predicted-price group', 'center');
  strip(s, 'Group-wise correction lifts the most expensive group (88.6% → 89.3%) but lowers group 2 (90.3% → 89.2%), so the final model keeps global CQR.');
  s.addNotes(note(6));
}

// =====================================================================
// 8. X1 vehicle age - Fig. 6 area + Fig. 7 forest
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'EXTENSION X1 · VEHICLE AGE');
  s.addText('A 10-year-old car lists at about 44% of a 1-year-old’s price', { placeholder: 'title' });
  figTag(s, 'FIG. 6 · AREA CHART — adjusted price vs age (B-spline, 95% band)', 0.6, 1.5, 6.1);
  const a = fig(s, 'fig06_age_price_area.png', 0.6, 1.82, 6.0, 3.2, 'Area chart of adjusted price versus vehicle age');
  figTag(s, 'FIG. 7 · FOREST PLOT — yearly price association by brand (HC3 95% CI)', 6.85, 1.5, 5.9);
  const b = fig(s, 'fig07_brand_age_forest.png', 6.85, 1.82, 5.85, 3.2, 'Forest plot of brand-level yearly price association');
  const yy = Math.max(a.y + a.h, b.y + b.h) + 0.12;
  bullets(s, [
    ['Flat, then steady decline: ', 'little change in years 1–2, about 44% left at 10 years and 11% at 20.'],
    ['Mixed model: −11.3% per year ', 'on average (30,000 cars, random brand slopes).'],
  ], 0.6, yy, 6.0, 1.2, 12.5);
  bullets(s, [
    ['Large brands agree: ', 'about −11% to −14% per year, with narrow intervals.'],
    ['Brand 24 (n = 478) is uncertain: ', '−1.1% per year, interval −2.8% to +0.7%; no headline claim.'],
  ], 6.85, yy, 5.85, 1.2, 12.5);
  strip(s, 'Read with care: these are cross-sectional associations between different cars of different ages, not the depreciation of one car over time.');
  s.addNotes(note(7));
}

// =====================================================================
// 9. X3 + X4 diagnostics - Fig. 9 bubble + Fig. 10 heatmap
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CONTENT' });
  kicker(s, 'EXTENSIONS X3 & X4 · DIAGNOSTICS');
  s.addText('Interval flags and v-features: useful signals, not proof', { placeholder: 'title' });
  figTag(s, 'FIG. 9 · BUBBLE CHART — who falls outside the 90% interval', 0.6, 1.5, 5.4);
  const a = fig(s, 'fig09_interval_outside_bubble.png', 0.6, 1.82, 5.3, 3.75, 'Bubble chart of share of cars below and above the interval by segment');
  bullets(s, [
    ['Overall 5.0% below, 4.9% above: ', 'exactly what a 90% interval should give.'],
    ['Price > 20,000: ', '10.5% above (2.1× average). Damage code 1: 6.6% below.'],
    ['Review flags only, ', 'not confirmed bargains or overpricing.'],
  ], 0.6, a.y + a.h + 0.12, 5.3, 1.35, 12);

  figTag(s, 'FIG. 10 · HEATMAP — 15 v-features (Spearman r)', 6.3, 1.5, 4.4);
  const b = fig(s, 'fig10_vfeature_corr_heatmap.png', 6.3, 1.82, 4.6, 4.95, 'Heatmap of correlations between v-features and known variables');
  label(s, 'What we found', 10.0 + 0.95, 1.5, 1.8);
  bullets(s, [
    ['v_3 ', 'tracks age (+0.83) and price (−0.93).'],
    ['v_0, v_12, v_8 ', 'rise with price (r ≈ +0.85).'],
    ['Rank 13 of 15 ', 'at tolerance 1e−6: near-collinear block.'],
    ['Meaning unknown: ', 'correlation does not decode the fields.'],
  ], 10.95, 1.85, 1.8, 4.6, 11.5);
  s.addNotes(note(8));
}

// =====================================================================
// 10. Conclusions - dark
// =====================================================================
{
  const s = pres.addSlide({ masterName: 'CLOSING_DARK' });
  kicker(s, 'CONCLUSIONS', PALE_TEAL);
  s.addText('What we found, and where the evidence stops', { placeholder: 'title' });
  [['RQ1 · Features', '78%', 'of attribution comes from anonymous v-features (Fig. 3); target encoding adds +8 RMSE at most, not distinguishable from zero.'],
   ['RQ2 · Models', '−46%', 'RMSE vs KNN (1,223 vs 2,255, Fig. 2); a third of it from the algorithm alone (Fig. 4), and LightGBM still improves with more data (Fig. 8).'],
   ['RQ3 · Failures', '11.4% vs 4.2%', 'median error on cheapest vs priciest cars (Fig. 5); 90% intervals on target overall, uneven by price group (Fig. 11).'],
  ].forEach(([tag, big, txt], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.6, 3.9, 2.65, NAVY2);
    T(s, tag, { x: x + 0.25, y: 1.77, w: 3.4, h: 0.3, fontSize: 12, bold: true, color: PALE_TEAL, charSpacing: 1 });
    T(s, big, { x: x + 0.25, y: 2.1, w: 3.4, h: 0.62, fontSize: 30, bold: true, color: i === 2 ? 'F4A261' : 'FFFFFF' });
    T(s, txt, { x: x + 0.25, y: 2.78, w: 3.4, h: 1.4, fontSize: 12.5, color: 'E3E8ED', valign: 'top' });
  });
  const col = (x, title, items) => {
    T(s, title, { x, y: 4.55, w: 5.8, h: 0.35, fontSize: 16, bold: true, color: 'FFFFFF' });
    T(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
      { x, y: 4.95, w: 5.8, h: 1.95, fontSize: 13.5, color: 'E3E8ED', paraSpaceAfter: 5, valign: 'top' });
  };
  col(0.6, 'Limitations', ['Benchmark reused from earlier rounds: internal, not blind', 'Time check covers only 8 listing days',
    'v-feature meanings unknown; age effects are associations (Fig. 6–7)', 'Interval flags (Fig. 9) are model disagreements, not mispricing']);
  col(6.9, 'Next steps', ['Validate on later, newly labelled listings', 'Confirm v-feature origins with the data provider',
    'Try a relative-error objective to help cheap cars', 'Monitor group coverage of the intervals over time']);
  s.addNotes(note(9));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (applyTheme) await applyTheme(OUT, THEME);
  console.log('written ' + OUT);
})();
