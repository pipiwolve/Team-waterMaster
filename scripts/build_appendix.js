// Team waterMaster - English technical appendix (Word).
// Format: Times New Roman, black, 12 pt (small four) body text, justified paragraphs;
// figure captions below figures and table captions above tables, 10.5 pt (five), centred;
// formulas as native Word equations. Build from the project root:
//   python scripts/final_figures.py   then   node scripts/build_appendix.js
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, HeadingLevel, TabStopType, Footer, PageNumber, VerticalAlign, ImportedXmlComponent,
} = require('docx');

const ROOT = path.resolve(__dirname, '..');
const FIG = (f) => path.join(ROOT, 'figures', 'final', 'appendix', f); // black-text figure set
const OUT = path.join(ROOT, 'reports', 'Team-waterMaster-Appendix.docx');

const FONT = 'Times New Roman';
const BODY = 24;    // half-points: 12 pt = small four
const CAP = 21;     // 10.5 pt = five
const BLACK = '000000';
const TEXT_W = 9026; // A4 width 11906 - 2 x 1440 margins (DXA)

// ---------------------------------------------------------------- text helpers
// inline markup: **bold**, *italic*, _{sub}, ^{sup}
function runs(text, size = BODY, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun(Object.assign({ text: text.slice(last, m.index), font: FONT, size, color: BLACK }, base)));
    const t = m[0];
    const o = { font: FONT, size, color: BLACK };
    if (t.startsWith('**')) out.push(new TextRun(Object.assign(o, base, { text: t.slice(2, -2), bold: true })));
    else if (t.startsWith('*')) out.push(new TextRun(Object.assign(o, base, { text: t.slice(1, -1), italics: true })));
    else if (t.startsWith('_{')) out.push(new TextRun(Object.assign(o, base, { text: t.slice(2, -1), subScript: true })));
    else out.push(new TextRun(Object.assign(o, base, { text: t.slice(2, -1), superScript: true })));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun(Object.assign({ text: text.slice(last), font: FONT, size, color: BLACK }, base)));
  return out;
}
const body = [];
const P = (text, o = {}) => body.push(new Paragraph(Object.assign({
  children: runs(text), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 300 } }, o)));
const H1 = (text) => body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text, font: FONT, size: BODY, bold: true, color: BLACK })] }));
const H2 = (text) => body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text, font: FONT, size: BODY, bold: true, color: BLACK })] }));

let tableNo = 0, figNo = 0, eqNo = 0;
function tableCaption(text) {
  tableNo += 1;
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 },
    children: runs(`Table ${tableNo}. ${text}`, CAP) }));
  return tableNo;
}
function figure(file, widthIn, caption) {
  const b = fs.readFileSync(FIG(file)); const w = b.readUInt32BE(16), h = b.readUInt32BE(20);
  const W = Math.round(widthIn * 96), H = Math.round(W * h / w);
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 60 },
    children: [new ImageRun({ type: 'png', data: b, transformation: { width: W, height: H },
      altText: { title: caption, description: caption, name: file } })] }));
  figNo += 1;
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: runs(`Figure ${figNo}. ${caption}`, CAP) }));
  return figNo;
}
// three-line academic table: thick top and bottom rules, thin rule under the header
function table(headers, rows, widths, align, keep = false) {
  const total = widths.reduce((a, b) => a + b, 0);
  const none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
  const thick = { style: BorderStyle.SINGLE, size: 12, color: BLACK };
  const thin = { style: BorderStyle.SINGLE, size: 6, color: BLACK };
  const mk = (cells, r, last) => new TableRow({ cantSplit: true, tableHeader: r === 0, children: cells.map((c, i) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    borders: { top: r === 0 ? thick : none, bottom: r === 0 ? thin : (last ? thick : none), left: none, right: none },
    children: [new Paragraph({ keepNext: keep && !last, alignment: (align && align[i] === 'r') ? AlignmentType.RIGHT : (align && align[i] === 'c') ? AlignmentType.CENTER : AlignmentType.LEFT,
      spacing: { before: 0, after: 0, line: 260 }, children: runs(String(c), BODY, r === 0 ? { bold: true } : {}) })],
  })) });
  body.push(new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
    rows: [mk(headers, 0, false), ...rows.map((r, k) => mk(r, k + 1, k === rows.length - 1))] }));
  body.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
}

// ---------------------------------------------------------------- math helpers (native Word OMML)
// Equations are written directly in Office Math Markup so that delimiters, accents and
// function names are encoded explicitly (no plain-text symbols that viewers may misread).
const esc = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const MR = (t, plain) => `<m:r>${plain ? '<m:rPr><m:sty m:val="p"/><m:nor/></m:rPr>' : ''}<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:color w:val="000000"/></w:rPr><m:t xml:space="preserve">${esc(t)}</m:t></m:r>`;
const v = (t) => MR(t, false);            // italic variable
const t = (t_) => MR(t_, true);           // upright text, numbers, operators, names
const cat = (...xs) => xs.join('');
const sb = (e, s_) => `<m:sSub><m:e>${e}</m:e><m:sub>${s_}</m:sub></m:sSub>`;
const sp = (e, s_) => `<m:sSup><m:e>${e}</m:e><m:sup>${s_}</m:sup></m:sSup>`;
const fr = (n, d) => `<m:f><m:num>${n}</m:num><m:den>${d}</m:den></m:f>`;
const sqrtx = (e) => `<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>${e}</m:e></m:rad>`;
const sumx = (e) => `<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr><m:sub>${cat(v('i'), t('=1'))}</m:sub><m:sup>${v('n')}</m:sup><m:e>${e}</m:e></m:nary>`;
const dl = (e, b_ = '(', e_ = ')') => `<m:d><m:dPr><m:begChr m:val="${esc(b_)}"/><m:endChr m:val="${esc(e_)}"/></m:dPr><m:e>${e}</m:e></m:d>`;
const absx = (e) => dl(e, '|', '|');
const hat = (e) => `<m:acc><m:accPr><m:chr m:val="\u0302"/></m:accPr><m:e>${e}</m:e></m:acc>`;
const barx = (e) => `<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>${e}</m:e></m:bar>`;
const fnx = (name, e) => `<m:func><m:fName>${t(name)}</m:fName><m:e>${e}</m:e></m:func>`;
const yh = () => sb(hat(v('y')), v('i'));
const yy = () => sb(v('y'), v('i'));
function eq(xml, where) {
  eqNo += 1;
  const om = ImportedXmlComponent.fromXmlString(`<m:oMath>${xml}</m:oMath>`).root[0];
  body.push(new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: TEXT_W / 2 }, { type: TabStopType.RIGHT, position: TEXT_W }],
    spacing: { before: 100, after: 100 }, keepNext: !!where,
    children: [new TextRun({ text: '\t', font: FONT, size: BODY }), om, new TextRun({ text: `\t(${eqNo})`, font: FONT, size: BODY, color: BLACK })] }));
  if (where) P(where);
  return eqNo;
}

// =====================================================================
// Title block
// =====================================================================
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: runs('**Team-waterMaster-Appendix**') }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: runs('**Predicting Used-Car Prices: Prediction Accuracy, Feature Value and Uncertainty**') }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: runs('DSC5001 Statistical Machine Learning I · Team waterMaster · 27 November 2026') }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs('Yi Zheng (60901579); Wei Bingqing (60961670); JIANG Jianing (60694410); CHEN Pengjian (60214097)') }));

// =====================================================================
H1('A1. Purpose and Scope');
P('This appendix documents the data, protocol, models, formulas, full result tables and code behind the slides. All numbers are read from the saved result files of the final run (seed 20261026). Prices are in the original units of the dataset, which are not stated by the data provider and are therefore written as “price units”.');
P('The project answers three research questions. **RQ1**: what do vehicle attributes, listing context and the anonymous fields v_0–v_14 add to price prediction? **RQ2**: how much do flexible models improve on linear and nearest-neighbour baselines, and how much of the gain comes from the algorithm, the amount of data and the features? **RQ3**: where do the better models still fail, and how reliable are their prediction intervals? Four extensions (X1–X4) examine vehicle age, learning curves, interval discrepancies and the anonymous fields; two depth experiments (D1, D2) examine feature removal and group-wise interval calibration.');

// =====================================================================
H1('A2. Data and Cleaning');
P('The data are the Tianchi “Used Car Price Prediction” files (dataset ID 220539). Only the training file contains the target price; test sets A and B are used for schema checks and for demonstration predictions, never for scoring. Files are separated by a single space and none contains a duplicated SaleID.');
tableCaption('Source files');
table(['File', 'Rows', 'Columns', 'Has price', 'Duplicated SaleID'], [
  ['used_car_train_20200313.csv', '150,000', '31', 'Yes', '0'],
  ['used_car_testA_20200313.csv', '50,000', '30', 'No', '0'],
  ['used_car_testB_20200421.csv', '50,000', '30', 'No', '0'],
], [3626, 1300, 1300, 1300, 1500], ['l', 'r', 'r', 'c', 'r']);
P('Cleaning is deterministic and does not use the target. Anomalies are kept and flagged rather than deleted, so that the model can learn whether they carry information. Month replacement and power capping are modelling assumptions, not corrections of true values.');
tableCaption('Data anomalies in the 150,000 labelled rows and their treatment');
table(['Issue', 'Rows', 'Treatment'], [
  ['notRepairedDamage recorded as “-”', '24,324', 'Set to missing; missing-damage flag kept; code 1 is named “damage code 1” only'],
  ['power recorded as 0', '12,829', 'Set to missing; flag power_zero'],
  ['registration month “00”', '11,347', 'Month set to 01, year kept; flag regDate_month_missing'],
  ['power above 600', '143', 'Capped at 600; flag power_capped'],
  ['seller / offerType', '—', 'Constant or nearly constant; dropped'],
], [3300, 1100, 4626], ['l', 'r', 'l']);
P('In the 90,000 training rows the price ranges from 11 to 99,999, with quartiles 1,300, 3,250 and 7,700. The skewness is 3.40 on the raw scale and −0.27 for log(1 + price). Figure 1 uses log-spaced bins, so the right tail appears almost symmetric.');
figure('fig01_price_histogram.png', 5.9, 'Listing price of the 90,000 training cars (histogram, log-spaced bins)');

// =====================================================================
H1('A3. Evaluation Protocol');
P('The 150,000 labelled rows are permuted once with numpy default_rng(20261026) and split into 90,000 training rows, 30,000 calibration rows and 30,000 benchmark rows. The training rows alone are used for five-fold cross-validation (CV), model selection, the choice between raw and log targets, and the number of trees. The calibration rows are used only to correct prediction intervals. The benchmark rows are used only for the final comparison and diagnostics.');
P('Inside each outer CV fold, 10% of the fold’s training part is set aside for early stopping before any encoder is fitted, so validation labels never enter the target encoding. The final number of trees is the median of the five early-stopping results. The selection rule (lowest five-fold CV RMSE on the original price scale) and the selected model were written to protocol_before_run.json and frozen_selection.json before the benchmark was scored. The benchmark had been viewed in earlier project rounds, so it is an internal test rather than a blind test; later diagnostics did not change the selection.');

// =====================================================================
H1('A4. Features and Models');
tableCaption('Feature groups used by the tree models');
table(['Group', 'Content', 'Fitting boundary'], [
  ['BASE', 'Vehicle categories, power, kilometres, anomaly flags', 'Row-wise, no fitting'],
  ['G1', 'Age, registration and listing calendar fields', 'Row-wise, no fitting'],
  ['G2', 'Kilometres per year, power transforms, age interactions', 'Row-wise, no fitting'],
  ['G3', 'Target statistics of log(1 + price) by brand, model, name, region and brand × age', 'Out-of-fold for training rows; mapping only for new rows'],
  ['G4', 'Frequency encodings and region prefix', 'Fitted on training rows only'],
  ['G5', 'v_0–v_14, three PCA components and five fixed products', 'Scaling and PCA fitted on training rows only'],
], [900, 4626, 3500], ['l', 'l', 'l']);
P('Target statistics use the smoothed mean in Equation (1), with *z* = log(1 + price) and smoothing strength *m* = 20. Medians and standard deviations are left missing for categories with fewer than 5 rows, and unseen categories receive the global mean. SaleID and price never enter the input matrix.');
eq(cat(sb(t('TE'), v('c')), t('='), fr(cat(sb(v('n'), v('c')), sb(barx(v('z')), v('c')), t('+'), v('m'), v('μ')), cat(sb(v('n'), v('c')), t('+'), v('m')))),
  'where *n*_{c} is the number of fitting rows in category *c*, *z̄*_{c} their mean of *z*, and *μ* the mean of *z* over all fitting rows.');
P('Predictions on the log scale are transformed back with Equation (2); the clipping at 14 only guards against numerical overflow, and every observed price lies below *e*^{14} − 1.');
eq(cat(hat(v('y')), t('='), fnx('max', dl(cat(t('0,'), t(' '), fnx('exp', dl(fnx('min', dl(cat(fnx('max', dl(cat(hat(v('z')), t(','), t(' '), t('0')))), t(','), t(' '), t('14')))), '[', ']')), t('−'), t('1')), '{', '}'))));
tableCaption('Model settings');
table(['Model', 'Settings'], [
  ['LightGBM (all tree models)', 'learning_rate 0.05, num_leaves 63, min_child_samples 30, colsample_bytree 0.8, subsample 0.85 (every iteration), reg_lambda 1, deterministic; at most 1,400 trees, early-stopping patience 100'],
  ['Selected model', 'LightGBM, raw price target, all feature groups, 1,086 trees'],
  ['Quantile models (intervals)', 'LightGBM on log(1 + price), quantiles 0.05 and 0.95 with 1,379 and 1,094 trees'],
  ['Ridge regression', 'alpha = 1; numeric median imputation and standardisation, one-hot categories'],
  ['Spline regression', 'Ridge (alpha = 1) plus cubic splines with 8 knots on age, kilometres and log power'],
  ['KNN (original baseline)', 'k = 5, ball tree, 19 standardised numeric fields, fixed 20,000-row subsample'],
  ['Polynomial interactions (original)', 'Original “poly_full” design of the proposal'],
], [3000, 6026], ['l', 'l']);

// =====================================================================
H1('A5. Metrics and Statistical Formulas');
P('Point predictions are scored on the original price scale for *n* cars with true prices *y*_{i} and predictions *ŷ*_{i}. RMSE is the selection metric; MAE, the median absolute percentage error (MedAPE), the weighted absolute percentage error (WAPE) and R^{2} are reported alongside. All prices are at least 11, so the relative errors are well defined.');
eq(cat(t('RMSE'), t('='), sqrtx(cat(fr(t('1'), v('n')), sumx(sp(dl(cat(yh(), t('−'), yy())), t('2')))))));
eq(cat(t('MAE'), t('='), fr(t('1'), v('n')), sumx(absx(cat(yh(), t('−'), yy())))));
eq(cat(t('MedAPE'), t('='), t('100'), t('×'), fnx('median', dl(fr(absx(cat(yh(), t('−'), yy())), yy())))));
eq(cat(t('WAPE'), t('='), t('100'), t('×'), fr(sumx(absx(cat(yh(), t('−'), yy()))), sumx(yy()))));
eq(cat(sp(v('R'), t('2')), t('='), t('1'), t('−'), fr(sumx(sp(dl(cat(yy(), t('−'), yh())), t('2'))), sumx(sp(dl(cat(yy(), t('−'), barx(v('y')))), t('2'))))));
P('**Conformal calibration.** For nominal coverage 1 − *α* = 0.90 and *n*_{cal} = 30,000 calibration scores, the correction *Q* is the *k*-th smallest score with *k* given by Equation (8).');
eq(cat(v('Q'), t('='), sb(v('s'), dl(v('k'))), t(','), t('    '), v('k'), t('='), dl(cat(dl(cat(sb(v('n'), t('cal')), t('+'), t('1'))), dl(cat(t('1'), t('−'), v('α')))), '⌈', '⌉')));
P('Absolute conformal uses scores |*y*_{i} − *ŷ*_{i}| and the interval [max(*ŷ* − *Q*, 0), *ŷ* + *Q*]; log conformal applies the same rule to log(1 + price). Conformalized quantile regression (CQR) uses the 0.05 and 0.95 quantile predictions *q̂*_{lo} and *q̂*_{hi} on the log scale and the scores in Equation (9); the final interval is Equation (10), transformed back with Equation (2).');
eq(cat(sb(v('s'), v('i')), t('='), fnx('max', dl(cat(sb(hat(v('q')), t('lo')), dl(sb(v('x'), v('i'))), t('−'), sb(v('z'), v('i')), t(','), t(' '), sb(v('z'), v('i')), t('−'), sb(hat(v('q')), t('hi')), dl(sb(v('x'), v('i')))), '{', '}'))));
eq(dl(cat(sb(hat(v('q')), t('lo')), dl(v('x')), t('−'), v('Q'), t(','), t(' '), sb(hat(v('q')), t('hi')), dl(v('x')), t('+'), v('Q')), '[', ']'));
P('Intervals [*l*, *u*] are also compared by the interval score in Equation (11), where 1{·} is the indicator function; with *α* = 0.1 the penalty factor 2/*α* equals 20, and lower values are better.');
eq(cat(t('IS'), t('='), dl(cat(v('u'), t('−'), v('l'))), t('+'), fr(t('2'), v('α')), dl(cat(v('l'), t('−'), v('y'))), sb(t('1'), dl(cat(v('y'), t('<'), v('l')), '{', '}')), t('+'), fr(t('2'), v('α')), dl(cat(v('y'), t('−'), v('u'))), sb(t('1'), dl(cat(v('y'), t('>'), v('u')), '{', '}'))));
P('Coverage proportions *p̂* = *k*/*n* are reported with the Wilson 95% interval in Equation (12), *z* = 1.96. These are pointwise intervals without multiple-comparison correction.');
eq(fr(cat(hat(v('p')), t('+'), fr(sp(v('z'), t('2')), cat(t('2'), v('n'))), t('±'), v('z'), sqrtx(cat(fr(cat(hat(v('p')), dl(cat(t('1'), t('−'), hat(v('p'))))), v('n')), t('+'), fr(sp(v('z'), t('2')), cat(t('4'), sp(v('n'), t('2'))))))), cat(t('1'), t('+'), fr(sp(v('z'), t('2')), v('n')))));
P('**Bootstrap.** Differences between two fitted models are evaluated on the same resampled benchmark cars (paired row bootstrap; 1,000 replicates for the selected model versus KNN, 600 for D1), so the intervals are conditional on the fitted models and do not include retraining uncertainty. Group errors use row bootstrap within groups; the date-split test uses a listing-day cluster bootstrap (2,000 replicates).');

// =====================================================================
H1('A6. RQ2: Model Comparison');
P('Table 5 lists all candidates and Figure 2 compares their benchmark RMSE. CV values are means ± standard deviations over the five folds (not confidence intervals). KNN and the polynomial model were refitted with their frozen original settings and were not re-tuned by CV.');
tableCaption('Candidate models: five-fold CV on training rows and scores on the 30,000 benchmark cars');
table(['Model', 'CV RMSE', 'RMSE', 'MAE', 'R²', 'MedAPE (%)'], [
  ['LightGBM · raw price · all features (selected)', '1,271.0 ± 62.5', '1,223.3', '551.8', '0.9730', '6.38'],
  ['LightGBM · log price · all features', '1,409.4 ± 76.6', '1,305.7', '579.6', '0.9692', '5.49'],
  ['LightGBM · log price · no target encoding', '1,414.1 ± 67.5', '1,329.9', '594.5', '0.9680', '5.87'],
  ['Spline regression · log price', '1,962.5 ± 60.9', '1,893.3', '901.2', '0.9352', '11.47'],
  ['Ridge regression · log price', '2,016.0 ± 56.1', '1,951.1', '948.3', '0.9312', '12.06'],
  ['KNN, k = 5 · original baseline', '—', '2,255.2', '1,040.7', '0.9081', '13.89'],
  ['LightGBM · log price · no v-features', '2,582.0 ± 145.7', '2,493.5', '1,186.9', '0.8876', '19.64'],
  ['Polynomial interactions · original', '—', '3,241.7', '2,042.8', '0.8101', '38.05'],
  ['Ridge regression · log price · no v-features', '3,671.5 ± 237.1', '3,573.8', '1,657.9', '0.7692', '25.59'],
  ['Ridge regression · raw price', '3,786.0 ± 88.9', '3,643.7', '2,111.8', '0.7601', '46.93'],
], [2926, 1800, 1000, 1100, 900, 1300], ['l', 'r', 'r', 'r', 'r', 'r']);
figure('fig02_model_rmse_bar.png', 6.2, 'Benchmark RMSE of the ten candidate models (horizontal bar chart; orange = selected, grey = original proposal baselines)');
P('Relative to KNN, the selected model changes RMSE by −1,031.9 (paired bootstrap 95% interval −1,136.8 to −923.0) and MAE by −488.9 (−508.5 to −472.1), a 45.8% reduction in RMSE. The original proposal’s linear baselines were not discarded; their historical results are listed in Table 6. They used the original validation protocol and are kept as a source record rather than merged with the current CV results. The refitted KNN reproduces the historical value exactly (2,255.2); the refitted polynomial model gives 3,241.7 against the historical 3,235.8 (a 0.18% difference).');
tableCaption('Historical baselines from the original proposal (original protocol)');
table(['Historical model', 'Test RMSE', 'Note'], [
  ['OLS, small feature set', '4,408.2', ''], ['OLS, full feature set', '3,427.1', ''], ['Ridge (L2), full', '3,435.2', 'alpha = 0.0001'],
  ['Lasso (L1), full', '3,488.2', 'alpha = 0.001; did not fully converge'], ['Polynomial interactions', '3,235.8', ''], ['KNN, k = 5', '2,255.2', 'Fit on 20,000 rows'],
], [3600, 1700, 3726], ['l', 'r', 'l']);

// =====================================================================
H1('A7. RQ1: Value of Feature Groups');
P('Figure 3 groups TreeSHAP attribution of the selected model into feature families. The share is the sum of mean absolute SHAP values of the features in a group divided by the sum over all 61 features; it describes how the model uses its inputs and is not a causal effect or a share of price variance. The largest single features are v_0, v_0 × v_3 and v_3, followed by car model, kilometres and age in days.');
figure('fig03_shap_share_doughnut.png', 5.6, 'Share of mean |SHAP| by feature group for the selected model (doughnut chart)');
P('Experiment D1 removes the target statistics (G3) and the anonymous block (G5, including PCA components and products) from the selected recipe in a 2 × 2 design. Every cell uses the same 90,000 training rows and 1,086 trees without new early stopping; encoders are refitted inside each cell. Differences are “removed minus full” on the same 30,000 benchmark cars, with 600 paired bootstrap replicates.');
tableCaption('D1 feature removal for the raw-price LightGBM recipe');
table(['Configuration', 'RMSE', 'MAE', 'ΔRMSE vs full', '95% interval of ΔRMSE'], [
  ['Full model', '1,223.3', '551.8', '—', '—'],
  ['Without target encoding (G3)', '1,231.5', '552.9', '+8.2', '−5.8 to +22.6'],
  ['Without v-features (G5)', '2,282.4', '1,144.7', '+1,059.1', '+939.9 to +1,197.8'],
  ['Without G3 and G5', '2,252.1', '1,133.3', '+1,028.8', '+915.5 to +1,178.5'],
], [3026, 1200, 1200, 1500, 2100], ['l', 'r', 'r', 'r', 'r']);
P('Removing the v-features increases RMSE by more than 1,000, while the effect of removing target encoding is small and its interval contains zero. Without the v-features, additionally removing target encoding lowers RMSE by 30.4, and the RMSE interaction (both − without v − without TE + full) is −38.6: removal effects are conditional on the retained inputs and do not add up. In the log-price protocol, removing the v-features raises five-fold CV MAE from 583.6 to 1,192.1 (+104.3%), and removing target encoding raises it to 594.4 (+1.8%).');

// =====================================================================
H1('A8. RQ2: Sources of Improvement');
P('To separate algorithm, data and feature effects, every 20,000-row configuration shares the same training subsample and all configurations are scored on the same 30,000 benchmark cars. The original 19-column transformation is fitted once without labels.');
tableCaption('Controlled comparison (subsample seed 20261026)');
table(['Algorithm', 'Training rows', 'Inputs', 'RMSE', 'MAE'], [
  ['KNN', '20,000', 'Original 19 columns', '2,255.2', '1,040.7'],
  ['LightGBM', '20,000', 'Original 19 columns', '1,514.8', '680.4'],
  ['LightGBM', '20,000', 'All feature groups', '1,414.2', '629.7'],
  ['LightGBM', '90,000', 'Original 19 columns', '1,342.2', '600.7'],
  ['LightGBM', '90,000', 'All feature groups', '1,223.3', '551.8'],
], [1700, 1600, 2726, 1500, 1500], ['l', 'r', 'l', 'r', 'r']);
P('Along the path KNN → LightGBM on the same data → 90,000 rows → all features, RMSE falls from 2,255.2 to 1,514.8, 1,342.2 and 1,223.3, i.e. by 32.8%, 11.4% and 8.9% at each step (Figure 4). The order of the steps changes the size of each step, so the percentages are not unique shares and should not be added.');
figure('fig04_rmse_waterfall.png', 5.6, 'Benchmark RMSE when one element is changed at a time (waterfall chart)');
tableCaption('Sensitivity of the 20,000-row configurations to the subsample (three seeds)');
table(['Configuration', 'RMSE mean ± SD', 'MAE mean ± SD'], [
  ['KNN · original 19 columns', '2,276.4 ± 20.1', '1,045.1 ± 4.3'],
  ['LightGBM · all feature groups', '1,431.9 ± 30.0', '631.2 ± 3.6'],
  ['LightGBM · original 19 columns', '1,531.7 ± 38.4', '678.3 ± 3.6'],
], [4026, 2500, 2500], ['l', 'r', 'r']);
P('**Learning curve (X2).** From the 90,000 training rows, 18,000 are fixed as a validation set and the remaining 72,000 form the sampling pool. Each training size is drawn with seeds 20261026, 20261027 and 20261028, giving 42 fits; SD and min–max describe sampling and algorithm randomness of this design, not population confidence intervals. The two curves compare complete recipes (raw-price LightGBM with all features against log-price ridge with the raw v-features), not the same inputs.');
tableCaption('Validation RMSE by training size (mean ± SD over three seeds)');
table(['Training rows', 'LightGBM · raw price · all features', 'Ridge regression · log price'], [
  ['1,000', '2,627.2 ± 85.1', '2,169.0 ± 15.4'], ['2,000', '2,207.2 ± 120.1', '2,174.1 ± 36.9'], ['5,000', '1,806.8 ± 49.3', '2,137.2 ± 35.5'],
  ['10,000', '1,636.9 ± 9.9', '2,108.3 ± 18.2'], ['20,000', '1,517.6 ± 84.1', '2,092.7 ± 7.7'], ['40,000', '1,397.0 ± 20.9', '2,086.5 ± 1.7'],
  ['72,000', '1,264.6 ± 7.8', '2,086.3 ± 0.0'],
], [2026, 3500, 3500], ['r', 'r', 'r']);
P('The average improvement per doubling of the training size is summarised by the slope *b* of a log–log fit, Equation (13).');
eq(cat(fnx('log', t('RMSE')), t('='), v('a'), t('+'), v('b'), fnx('log', v('n')), t(','), t('    '), t('reduction per doubling'), t('='), t('100'), dl(cat(t('1'), t('−'), sp(t('2'), v('b')))), t('%')));
P('For LightGBM the reduction per doubling is 10.79% for the original seed and 10.34%–10.97% across the three seeds; for ridge it is 0.57%–0.95%. Actual steps differ (18.11% from 1,000 to 2,000 rows, 6.03% from 20,000 to 40,000 rows for the original seed), so the summary is not a forecast for every doubling.');
figure('fig08_learning_curve_line.png', 5.6, 'Validation RMSE versus training size (line chart; line = mean of three seeds, band = min–max)');

// =====================================================================
H1('A9. RQ3: Where the Models Fail');
P('Benchmark cars are grouped by quartiles of the true price, using the quartile edges of the training prices (1,300, 3,250 and 7,700). Table 11 reports the selected model and the median percentage error of two comparison models; Figure 6 adds bootstrap 95% intervals.');
tableCaption('Errors by true-price quartile on the benchmark');
table(['Quartile', 'n', 'MAE', 'MedAPE (%)', 'WAPE (%)', 'MedAPE log model (%)', 'MedAPE KNN (%)'], [
  ['Q1 (cheapest)', '7,587', '186.9', '11.45', '25.21', '5.18', '18.48'],
  ['Q2', '7,404', '306.7', '6.88', '14.10', '5.73', '13.80'],
  ['Q3', '7,535', '547.1', '5.37', '10.64', '5.70', '12.79'],
  ['Q4 (most expensive)', '7,474', '1,169.7', '4.18', '7.44', '5.34', '12.08'],
], [1826, 900, 1000, 1200, 1200, 1500, 1400], ['l', 'r', 'r', 'r', 'r', 'r', 'r']);
figure('fig05_error_by_price_quartile.png', 5.6, 'Median absolute percentage error by true-price quartile (grouped column chart; error bars = bootstrap 95% intervals)');
P('Absolute errors grow with price, but relative errors are largest for cheap cars. The log-price model reduces the cheapest-quartile MedAPE from 11.45% to 5.18% at the cost of a higher overall RMSE (1,305.7), a genuine trade-off between absolute and relative accuracy; the selected model follows the pre-declared RMSE rule. By age, cars up to three years old have MAE 1,261.3 and MedAPE 3.77%, while cars older than fifteen years have MAE 286.6 and MedAPE 9.01%.');
P('**Short-term temporal check.** Whole listing days are split into training (2015-06-18 to 2016-03-24, 91,345 rows), calibration (2016-03-25 to 03-30, 29,542 rows) and test (2016-03-31 to 04-07, 29,113 rows). A random split with exactly the same sizes is the control. Encoders, point and quantile models are refitted in both settings with frozen settings.');
tableCaption('Date split versus a random split of the same size');
table(['Split', 'RMSE', 'MAE', 'CQR coverage (%)', 'CQR median width'], [
  ['Random, same sizes', '1,227.2', '549.2', '90.21', '1,260.3'],
  ['By listing date', '1,244.6', '557.4', '90.62', '1,328.2'],
], [2826, 1300, 1300, 1800, 1800], ['l', 'r', 'r', 'r', 'r']);
P('The date split raises RMSE by 1.4% and MAE by 1.5%. The listing-day cluster bootstrap gives a 95% interval of 1,178.2 to 1,315.7 for the date-split RMSE and 90.28% to 90.96% for CQR coverage. With only eight test dates, this is a short-term retrospective check, not evidence about seasonal or year-to-year stability.');

// =====================================================================
H1('A10. Prediction Intervals');
tableCaption('Four 90% interval methods on the 30,000 benchmark cars');
table(['Method', 'Coverage (%)', 'Median width', 'Mean width'], [
  ['Absolute conformal', '89.72', '2,684.3', '2,544.8'],
  ['Log-scale conformal', '89.77', '2,450.8', '4,419.6'],
  ['Quantile regression, uncalibrated', '80.64', '1,024.1', '2,136.0'],
  ['CQR (selected)', '90.08', '1,257.8', '2,389.0'],
], [3626, 1800, 1800, 1800], ['l', 'r', 'r', 'r']);
P('CQR reaches the nominal level with a median width of 46.9% of the absolute conformal width and 51.3% of the log conformal width. Its calibration correction is *Q* = 0.0214 on the log scale. Overall coverage has a Wilson 95% interval of 89.74% to 90.42%. Table 14 splits the benchmark into equal-sized quintiles of the predicted price.');
tableCaption('CQR coverage by quintile of the predicted price (benchmark)');
table(['Quintile', 'n', 'Covered', 'Coverage (%)', 'Wilson 95% interval (%)'], [
  ['Q1', '6,000', '5,473', '91.22', '90.47 to 91.91'], ['Q2', '6,000', '5,416', '90.27', '89.49 to 90.99'],
  ['Q3', '6,000', '5,450', '90.83', '90.08 to 91.54'], ['Q4', '6,000', '5,375', '89.58', '88.78 to 90.33'],
  ['Q5', '6,000', '5,311', '88.52', '87.69 to 89.30'],
], [1626, 1300, 1500, 1800, 2800], ['l', 'r', 'r', 'r', 'r']);
P('**D2: group-wise calibration.** Five predicted-price groups are fixed before the run, with edges at the 20th, 40th, 60th and 80th percentiles of the point predictions on each scenario’s own training rows. Each group receives its own CQR correction from the calibration labels if it has at least 200 calibration rows, otherwise the global correction. Two scenarios are evaluated: a development split inside the training data (54,000 fitting, 18,000 calibration, 18,000 evaluation) and the final 90,000 / 30,000 / 30,000 setting. Group counts, settings and the number of groups were not tuned on results.');
tableCaption('D2 overall comparison of global and group-wise CQR');
table(['Scenario', 'Method', 'Coverage (%)', 'Median width', 'Mean width', 'Interval score'], [
  ['Development', 'Global', '90.17', '1,394.9', '2,571.0', '3,614.6'],
  ['Development', 'Group-wise', '90.12', '1,387.2', '2,590.5', '3,608.3'],
  ['Benchmark', 'Global', '90.08', '1,257.8', '2,389.0', '3,282.7'],
  ['Benchmark', 'Group-wise', '90.02', '1,269.9', '2,410.1', '3,278.4'],
], [1726, 1500, 1400, 1400, 1400, 1600], ['l', 'l', 'r', 'r', 'r', 'r']);
tableCaption('D2 coverage by predicted-price group (Wilson 95% interval for the group-wise method)');
table(['Scenario', 'Group', 'n', 'Global (%)', 'Group-wise (%)', 'Wilson 95% (%)'], [
  ['Benchmark', '1', '5,976', '91.18', '90.50', '89.73 to 91.21'], ['Benchmark', '2', '6,083', '90.30', '89.15', '88.34 to 89.91'],
  ['Benchmark', '3', '5,835', '90.90', '91.43', '90.69 to 92.12'], ['Benchmark', '4', '5,992', '89.54', '89.77', '88.98 to 90.51'],
  ['Benchmark', '5', '6,114', '88.55', '89.34', '88.54 to 90.09'], ['Development', '1', '3,618', '89.44', '89.03', '87.97 to 90.00'],
  ['Development', '2', '3,585', '90.54', '90.96', '89.98 to 91.86'], ['Development', '3', '3,445', '90.71', '90.30', '89.27 to 91.25'],
  ['Development', '4', '3,711', '90.97', '90.22', '89.22 to 91.13'], ['Development', '5', '3,641', '89.18', '90.09', '89.07 to 91.01'],
], [1626, 900, 1100, 1500, 1700, 2200], ['l', 'c', 'r', 'r', 'r', 'r']);
figure('fig11_interval_coverage_dumbbell.png', 5.4, 'Benchmark coverage of 90% intervals by predicted-price group, global versus group-wise CQR (dumbbell chart; whiskers = Wilson 95% intervals)');
P('Group-wise calibration raises the highest group from 89.18% to 90.09% in development and from 88.55% to 89.34% on the benchmark, but lowers benchmark group 2 from 90.30% to 89.15%. Mean width rises from 2,389.0 to 2,410.1 and the interval score changes only from 3,282.7 to 3,278.4. Because the improvement is not uniform, the prediction interface keeps the global CQR. The D2 groups are defined on training predictions and therefore differ slightly from the benchmark quintiles in Table 14. Coverage guarantees rely on exchangeability and are marginal; they do not hold automatically for every brand, age group or future month.');

// =====================================================================
H1('A11. Extension X1: Vehicle Age and Brands');
P('The data are single cross-sectional observations of different cars, so all age results are associations between price and age, not the depreciation of one car over time. Figure 8 shows a B-spline regression (7 degrees of freedom) of *z* = log(1 + price) on age for the 90,000 training rows, controlling for kilometres, log power, power-missing, damage code 1, damage-missing, gearbox, body type, fuel type and brand, with HC3 standard errors. The curve is expressed relative to a one-year-old car.');
figure('fig06_age_price_area.png', 5.6, 'Adjusted listing price relative to a one-year-old car by vehicle age (area chart; dark band = 95% confidence band)');
P('At ten years the ratio of price + 1 relative to one year is 43.98% for the spline. Two model-based sensitivity curves that shift registration dates and rebuild all date-derived inputs give 46.39% (original) and 46.85% (keeping the month-missing flag); the original two curves correlate at 0.9982. These curves change several inputs jointly and are not causal effects of age.');
P('**Brand heterogeneity.** A mixed model with a random intercept and a random age slope by brand is fitted by maximum likelihood on a brand-stratified sample of about 30,000 training rows, Equation (14), where *j* indexes brands and *w* collects centred kilometres and the same control variables as above (except brand).');
eq(cat(sb(v('z'), v('ij')), t('='), sb(v('β'), t('0')), t('+'), sb(v('u'), cat(t('0'), v('j'))), t('+'), dl(cat(sb(v('β'), t('1')), t('+'), sb(v('u'), cat(t('1'), v('j'))))), sb(t('age'), v('ij')), t('+'), sp(v('γ'), t('T')), sb(v('w'), v('ij')), t('+'), sb(v('ε'), v('ij'))));
P('The fixed age slope is *β*_{1} = −0.1203, i.e. −11.33% per year. The likelihood-ratio statistic for the random slope is 888.3; all three optimisers warned that the estimate may lie on the boundary of the parameter space, so the p-value is treated as exploratory. As a sensitivity check, an OLS model with an age × brand interaction is fitted on all training rows with HC3 errors. The yearly association for brand *b* and its interval follow Equation (15).');
eq(cat(t('100'), dl(cat(fnx('exp', dl(sb(hat(v('β')), v('b')))), t('−'), t('1')), '[', ']'), t(','), t('    '), t('100'), dl(cat(fnx('exp', dl(cat(sb(hat(v('β')), v('b')), t('±'), t('1.96'), t('·'), sb(t('SE'), t('HC3'))))), t('−'), t('1')), '[', ']')));
tableCaption('Yearly price association by brand (OLS with HC3 errors; seven largest brands and brand 24)');
table(['Brand', 'Training rows', 'Yearly association (%)', 'HC3 95% interval (%)'], [
  ['0', '18,936', '−11.43', '−11.60 to −11.27'], ['1', '8,157', '−12.41', '−12.62 to −12.20'], ['4', '10,009', '−11.96', '−12.21 to −11.71'],
  ['6', '6,166', '−14.43', '−14.72 to −14.14'], ['9', '4,360', '−12.67', '−13.05 to −12.29'], ['10', '8,537', '−10.71', '−10.99 to −10.44'],
  ['14', '9,599', '−12.83', '−13.06 to −12.61'], ['24', '478', '−1.11', '−2.85 to +0.66'],
], [1326, 1900, 2800, 3000], ['c', 'r', 'r', 'r']);
figure('fig07_brand_age_forest.png', 5.2, 'Yearly price association by brand (forest plot; point = estimate, line = HC3 95% interval, dot size = listings)');
P('Brand 24 has only 159 rows in the mixed-model sample, where its point estimate is +0.48% per year; with 478 rows the OLS estimate is −1.11% with an interval that includes zero, so no headline claim is made for it. The correlation between brand price level and age slope depends on the reference age at which the level is measured (Table 18). The model-implied halving scale ln 2/(−*β*) for brands with at least 100 rows has median 5.30 years (range 4.23–12.96); it assumes the log-linear relation continues and is not an observed resale lifetime.');
tableCaption('Spearman correlation between brand level and age slope by reference age (28 brands)');
table(['Reference age (years)', 'Spearman correlation'], [
  ['1', '−0.484'], ['5', '+0.076'], ['10', '+0.639'], ['15', '+0.833'], ['12.42 (sample mean)', '+0.761'],
], [4513, 4513], ['l', 'r']);
P('A conditional OLS regression of *z* on the 90,000 training rows (HC3 errors) gives −11.87% per year without the v-features (95% interval −11.98% to −11.75%) and −1.08% once the v-features are added, showing how strongly the anonymous fields overlap with age.');

// =====================================================================
H1('A12. Extension X3: Cars Outside the Interval');
P('On the benchmark, 4.99% of cars lie below their CQR interval, 4.93% above it and 90.08% inside. About 10% outside is expected even when the method works as designed, so these cars are disagreements with the model rather than proven bargains or overpriced listings. The median gap to the point prediction is 21.12% for cars below and 17.05% for cars above the interval. Segments are defined by vehicle attributes or by the predicted price only and may overlap.');
tableCaption('Share of benchmark cars outside the 90% interval by segment');
table(['Segment', 'n', 'Below (%)', 'Above (%)'], [
  ['Damage code 1', '2,858', '6.65', '3.71'], ['Damage not reported', '4,965', '5.16', '4.51'], ['Power recorded as 0', '2,614', '5.70', '5.70'],
  ['Registration month unknown', '2,234', '4.79', '4.74'], ['Fuel type unknown', '1,769', '4.92', '5.14'], ['Age 0–3 years', '1,155', '5.63', '5.71'],
  ['Age above 15 years', '10,637', '4.32', '4.69'], ['Predicted price above 20,000', '1,481', '3.31', '10.47'],
], [4226, 1600, 1600, 1600], ['l', 'r', 'r', 'r']);
figure('fig09_interval_outside_bubble.png', 4.6, 'Share of cars below and above their 90% interval by segment (bubble chart; bubble size = number of cars)');

// =====================================================================
H1('A13. Extension X4: Anonymous Features');
P('Figure 11 shows Spearman correlations between v_0–v_14 and age, kilometres, power, the training median price of the brand and the listing price on the 90,000 training rows. The brand column is a target summary used only for description. v_3 correlates +0.83 with age and −0.93 with price, and v_0, v_12 and v_8 correlate about +0.85 with price, but these correlations do not reveal what the fields measure.');
figure('fig10_vfeature_corr_heatmap.png', 4.6, 'Spearman correlation of the 15 anonymous v-features with known variables (heatmap)');
tableCaption('Numerical rank of the standardised v-feature block');
table(['Relative tolerance', 'Numerical rank (of 15)'], [['10^{−3}', '12'], ['10^{−6}', '13'], ['10^{−9}', '15'], ['10^{−12}', '15']], [4513, 4513], ['l', 'r']);
P('At a relative tolerance of 10^{−6} the rank is 13 of 15, indicating near-linear dependence. This is a numerical diagnosis that depends on scale and tolerance, not an algebraic identity or a decoding of the fields.');

// =====================================================================
H1('A14. Limitations');
P('The benchmark was used in earlier project rounds, so it is not a blind test. The origin of the anonymous fields cannot be audited. The model comparison uses frozen configurations rather than equal tuning budgets, and KNN is limited to the original 20,000-row, 19-column representation. The temporal check covers only eight days. Interval guarantees are marginal and rely on exchangeability; subgroup coverage is not guaranteed. Age and brand results are cross-sectional associations. Relative errors for cheap cars remain high under the RMSE objective. No external labelled data were added in this project.');

// =====================================================================
H1('A15. Code and Reproduction');
P('All code is in the folder “code” delivered with this appendix (Python 3.12; package versions in requirements.txt: numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, matplotlib 3.11.2, statsmodels 0.15.0). The raw data are not bundled; place the three CSV files in code/data/raw. Yi Zheng (60901579), Wei Bingqing (60961670), JIANG Jianing (60694410) and CHEN Pengjian (60214097) keep the permanent copy at https://github.com/pipiwolve/Team-waterMaster.');
tableCaption('Code inventory');
table(['File', 'Purpose'], [
  ['run_project.py', 'Entry point: all, core, research, verify, report'],
  ['src/clean.py, src/features.py', 'Deterministic cleaning; feature groups with in-fold encoders'],
  ['src/inference.py, predict.py', 'Load saved models and predict prices with 90% intervals'],
  ['legacy_src/design.py', 'Original proposal baselines (KNN inputs, polynomial design)'],
  ['scripts/data_audit.py', 'Audit of the three source files and training rows'],
  ['scripts/train_evaluate.py', 'Five-fold CV, frozen selection, final fits, intervals, TreeSHAP'],
  ['scripts/robustness.py', 'Controlled comparison, date split, group errors and coverage'],
  ['scripts/age_association.py', 'Conditional age association with HC3 errors'],
  ['scripts/extended_research.py, research_extensions.py', 'Extensions X1–X4 and repeated learning curves'],
  ['scripts/research_depth.py', 'D1 feature removal and D2 group-wise calibration'],
  ['scripts/verify_*.py', 'Independent recomputation of metrics, splits and predictions'],
  ['scripts/final_figures.py', 'The eleven figures (one chart type each)'],
  ['scripts/build_appendix.js', 'This appendix'],
], [4026, 5000], ['l', 'l']);
P('Full reproduction: *python run_project.py all --output runs/reproduction --threads 4*. Checks only: *python run_project.py verify --output runs/reproduction*. With four threads the core stage takes about 8 minutes and the robustness stage about 4 minutes. Outputs are written to a new folder; existing results are never overwritten.');

// =====================================================================
H1('A16. Contribution Record');
P('Responsibilities below are as agreed by the team.');
tableCaption('Member responsibilities');
table(['Member (UID)', 'Responsibility', 'Related modules'], [
  ['Wei Bingqing (60961670)', 'Problem framing, EDA, target transformation', 'Data audit, exploratory figures, raw/log comparison'],
  ['CHEN Pengjian (60214097)', 'Cleaning, encoding, linear and regularised models', 'src, linear baselines, split and encoding checks'],
  ['Yi Zheng (60901579)', 'Ablation, error groups', 'Feature removal, group tables, coverage'],
  ['JIANG Jianing (60694410)', 'KNN, interactions, model comparison, learning curves', 'Core comparison, controlled experiments, learning curves (X2)'],
], [2400, 3200, 3426], ['l', 'l', 'l'], true);

// =====================================================================
H1('References');
[
  'Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.',
  'Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.',
  'Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems*, 32.',
  'Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.',
  'Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.',
  'Apley, D. W., & Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models. *Journal of the Royal Statistical Society: Series B*, 82(4), 1059–1086.',
  'Tianchi. Used Car Price Prediction, dataset ID 220539. https://tianchi.aliyun.com/dataset/220539',
  'Yi Zheng (60901579), Wei Bingqing (60961670), JIANG Jianing (60694410), and CHEN Pengjian (60214097). Source code for this appendix. https://github.com/pipiwolve/Team-waterMaster',
].forEach((t) => body.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 480, hanging: 480 }, spacing: { after: 80, line: 300 }, children: runs(t) })));

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: 'Team waterMaster', title: 'Team-waterMaster-Appendix', description: 'DSC5001 technical appendix',
  styles: {
    default: { document: { run: { font: FONT, size: BODY, color: BLACK } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: BODY, bold: true, color: BLACK }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: BODY, bold: true, color: BLACK }, paragraph: { spacing: { before: 180, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: CAP, color: BLACK })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log('written ' + OUT); });
