"""Final figure set for the report and presentation.

One figure per question, and every figure uses a different chart type:

  fig01  histogram          listing-price distribution (training rows)
  fig02  horizontal bar     benchmark RMSE of all candidate models
  fig03  doughnut           share of mean |SHAP| by feature group
  fig04  waterfall          RMSE change: algorithm -> data -> features
  fig05  grouped column     median % error by true-price quartile
  fig06  area + band        adjusted price vs vehicle age (B-spline, 95% CI)
  fig07  forest plot        brand-level yearly price association (HC3 95% CI)
  fig08  line + band        learning curve, mean and range over 3 seeds
  fig09  bubble scatter     share of cars below / above the 90% interval
  fig10  heatmap            anonymous v-features vs known variables (Spearman)
  fig11  dumbbell           90% interval coverage by predicted-price group

All numbers are read from saved results; nothing is re-estimated here.
Output: figures/final/*.png and figures/final/deck_data.json
"""
from pathlib import Path
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('WATERMASTER_RUN_ROOT', str(PROJECT)))
R = ROOT / 'results'
# FIG_BLACK_TEXT=1 writes a second set with all text in black to figures/final/appendix
# (used by the appendix, whose format requires black text); marks keep their colours.
BLACK_TEXT = os.environ.get('FIG_BLACK_TEXT') == '1'
OUT = ROOT / 'figures' / 'final' / ('appendix' if BLACK_TEXT else '')
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
NAVY, INK, TEAL, ORANGE, SLATE = '#13293D', '#1F2933', '#1B7F79', '#E07A2F', '#6B7A8F'
PALE_TEAL, GREY, GRID, MUTED = '#A7D3CF', '#B8C2CC', '#E3E8ED', '#4A5563'
def TC(c):
    return '#000000' if BLACK_TEXT else c
installed = {f.name for f in font_manager.fontManager.ttflist}
fonts = ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'] if BLACK_TEXT else ['Arial', 'Liberation Sans', 'DejaVu Sans']
family = next((f for f in fonts if f in installed), fonts[-1])
plt.rcParams.update({
    'font.family': family, 'font.size': 11, 'axes.edgecolor': '#C9D1DA', 'axes.labelcolor': TC(MUTED),
    'axes.labelsize': 11, 'text.color': TC('#1F2933'), 'legend.labelcolor': TC('#1F2933'), 'xtick.color': TC(MUTED), 'ytick.color': TC(MUTED), 'xtick.labelsize': 10.5,
    'ytick.labelsize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 10.5, 'savefig.dpi': 220, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08, 'figure.facecolor': 'white'})


def save(fig, name):
    fig.savefig(OUT / name, facecolor='white')
    plt.close(fig)
    print('saved', name)


def ygrid(ax):
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)


deck = {}

# ---------------------------------------------------------------- fig01 histogram
raw = pd.read_csv(ROOT / 'data/raw/used_car_train_20200313.csv', sep=' ', usecols=['price'])
split = np.load(R / 'core/split_indices.npz')
price = raw.price.values[split['train']]
edges = np.logspace(1, 5, 25)
counts, _ = np.histogram(price, bins=edges)
deck['hist'] = {'edges': edges.tolist(), 'counts': counts.tolist()}
skew_raw, skew_log = pd.Series(price).skew(), pd.Series(np.log1p(price)).skew()
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.hist(price, bins=edges, color=TEAL, edgecolor='white', lw=0.6)
ax.set_xscale('log'); ax.set_xlim(10, 1e5)
ax.set_xticks([10, 100, 1000, 10000, 100000]); ax.set_xticklabels(['10', '100', '1,000', '10,000', '100,000'])
med = np.median(price)
ax.axvline(med, color=ORANGE, lw=1.6, ls='--')
ax.set_xlabel('Listing price (price units, log scale)'); ax.set_ylabel('Number of listings')
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
ax.text(0.015, 0.95, (f'n = {len(price):,} training listings\nmedian = {med:,.0f} (dashed line)\n'
         f'skewness: raw price {skew_raw:.2f}, log(1 + price) {skew_log:.2f}').replace('-', '−'),
        transform=ax.transAxes, va='top', fontsize=10, color=TC(MUTED))
ygrid(ax); save(fig, 'fig01_price_histogram.png')

# ---------------------------------------------------------------- fig02 horizontal bar
tm = pd.read_csv(R / 'core/test_metrics.csv').set_index('model')
names = {'LightGBM_raw_all': 'LightGBM · raw price · all features (selected)',
         'LightGBM_log_all': 'LightGBM · log price · all features',
         'LightGBM_log_no_TE': 'LightGBM · log price · no target encoding',
         'Spline_log_v': 'Spline regression · log price',
         'Ridge_log_v': 'Ridge regression · log price',
         'Original_KNN_k5': 'KNN, k = 5 · original baseline',
         'LightGBM_log_no_v': 'LightGBM · log price · no v-features',
         'Original_poly_full': 'Polynomial interactions · original baseline',
         'Ridge_log_no_v': 'Ridge regression · log price · no v-features',
         'Ridge_raw_v': 'Ridge regression · raw price'}
tm = tm.loc[list(names)].sort_values('RMSE')
colors = [ORANGE if m == 'LightGBM_raw_all' else SLATE if m.startswith('Original') else TEAL for m in tm.index]
fig, ax = plt.subplots(figsize=(7.4, 4.0))
y = np.arange(len(tm))[::-1]
ax.barh(y, tm.RMSE, color=colors, height=0.62)
for yi, v in zip(y, tm.RMSE):
    ax.text(v + 40, yi, f'{v:,.0f}', va='center', fontsize=10, color=TC(INK))
ax.set_yticks(y); ax.set_yticklabels([names[m] for m in tm.index], fontsize=10.5, color=TC(INK))
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 4100); ax.set_xlabel('Benchmark RMSE on 30,000 held-out cars (price units; lower is better)')
ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
xgrid(ax)
ax.legend(handles=[Line2D([], [], marker='s', ls='', color=ORANGE, ms=9, label='Selected model'),
                   Line2D([], [], marker='s', ls='', color=TEAL, ms=9, label='Other candidates'),
                   Line2D([], [], marker='s', ls='', color=SLATE, ms=9, label='Original proposal baselines')],
          loc='upper right', fontsize=9.5)
save(fig, 'fig02_model_rmse_bar.png')

# ---------------------------------------------------------------- fig03 doughnut
shap = pd.read_csv(R / 'core/shap_importance.csv')
share = shap.groupby('group').mean_abs_SHAP.sum(); share = share / share.sum() * 100
groups = [('G5', 'Anonymous v-features'), ('BASE', 'Basic vehicle attributes'), ('G1', 'Date & age features'),
          ('G3', 'Target-encoded price statistics'), ('G2', 'Usage & interaction terms'), ('G4', 'Frequency & region counts')]
vals = [share[g] for g, _ in groups]
deck['shap'] = {g: float(share[g]) for g, _ in groups}
cols = [TEAL, NAVY, SLATE, ORANGE, PALE_TEAL, '#D5DCE3']
fig, ax = plt.subplots(figsize=(7.0, 3.4))
ax.pie(vals, colors=cols, startangle=90, counterclock=False, wedgeprops=dict(width=0.36, edgecolor='white', lw=1.5))
ax.text(0, 0.08, f'{vals[0]:.0f}%', ha='center', va='center', fontsize=22, fontweight='bold', color=TC(TEAL))
ax.text(0, -0.2, 'v-features', ha='center', va='center', fontsize=10.5, color=TC(MUTED))
ax.legend(handles=[Line2D([], [], marker='s', ls='', color=c, ms=11, label=f'{v:4.1f}%   {n}') for c, v, (_, n) in zip(cols, vals, groups)],
          loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=10.5, labelspacing=0.9, handletextpad=0.6)
ax.set_aspect('equal')
save(fig, 'fig03_shap_share_doughnut.png')

# ---------------------------------------------------------------- fig04 waterfall
cm = pd.read_csv(R / 'robustness/controlled_metrics.csv').set_index('model')
steps = [cm.loc['KNN_20k_old19_s20261026', 'RMSE'], cm.loc['LGBM_20k_old19_s20261026', 'RMSE'],
         cm.loc['LGBM_90k_old19', 'RMSE'], cm.loc['LGBM_90k_full', 'RMSE']]
labels = ['KNN baseline\n(20k rows,\n19 inputs)', 'Switch to\nLightGBM\n(same data)', 'Train on\n90k rows', 'Add engineered\nfeatures', 'Final model']
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.bar(0, steps[0], color=NAVY, width=0.6)
for i in range(1, 4):
    lo, hi = steps[i], steps[i - 1]
    ax.bar(i, hi - lo, bottom=lo, color=TEAL, width=0.6)
    ax.plot([i - 1 + 0.3, i - 0.3], [hi, hi], color=SLATE, lw=0.8, ls=':')
    ax.text(i, hi + 45, f'−{hi - lo:,.0f}\n(−{(hi - lo) / hi * 100:.1f}%)', ha='center', va='bottom', fontsize=10, color=TC(TEAL), fontweight='bold')
ax.plot([3.3, 3.7], [steps[3], steps[3]], color=SLATE, lw=0.8, ls=':')
ax.bar(4, steps[3], color=ORANGE, width=0.6)
ax.text(0, steps[0] + 45, f'{steps[0]:,.0f}', ha='center', va='bottom', fontsize=10.5, fontweight='bold', color=TC(NAVY))
ax.text(4, steps[3] + 45, f'{steps[3]:,.0f}', ha='center', va='bottom', fontsize=10.5, fontweight='bold', color=TC(ORANGE))
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=10, color=TC(INK)); ax.tick_params(axis='x', length=0)
ax.set_ylim(0, 2750); ax.set_ylabel('Benchmark RMSE (price units)')
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
ygrid(ax); save(fig, 'fig04_rmse_waterfall.png')

# ---------------------------------------------------------------- fig05 grouped column
ge = pd.read_csv(R / 'robustness/group_errors_with_CI.csv')
ge = ge[ge.dimension == 'price_quartile'].drop_duplicates(['level', 'model'])
mods = [('LightGBM_raw', 'LightGBM · raw price (selected)', ORANGE), ('LightGBM_log', 'LightGBM · log price', TEAL), ('Original_KNN', 'KNN baseline', GREY)]
qs = ['Q1', 'Q2', 'Q3', 'Q4']
medp = ge[ge.model == 'LightGBM_raw'].set_index('level').median_price
fig, ax = plt.subplots(figsize=(7.2, 3.6))
w = 0.26
for k, (m, lab, c) in enumerate(mods):
    d = ge[ge.model == m].set_index('level').loc[qs]
    x = np.arange(4) + (k - 1) * w
    ax.bar(x, d.MedAPE_pct, width=w * 0.92, color=c, label=lab,
           yerr=[d.MedAPE_pct - d.MedAPE_pct_CI95_low, d.MedAPE_pct_CI95_high - d.MedAPE_pct], error_kw=dict(ecolor=MUTED, lw=0.8, capsize=2))
    for xi, v in zip(x, d.MedAPE_pct):
        ax.text(xi, v + 0.7, f'{v:.1f}', ha='center', va='bottom', fontsize=9, color=TC(INK))
qlab = ['Q1 · cheapest', 'Q2', 'Q3', 'Q4 · most expensive']
ax.set_xticks(range(4)); ax.set_xticklabels([f'{q}\nmedian price {medp[l]:,.0f}' for q, l in zip(qlab, qs)], fontsize=10, color=TC(INK))
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Median absolute error\n(% of true price)'); ax.set_ylim(0, 22); ax.set_yticks([0, 5, 10, 15, 20])
ax.legend(loc='upper right', ncol=1, fontsize=10)
ygrid(ax); save(fig, 'fig05_error_by_price_quartile.png')

# ---------------------------------------------------------------- fig06 area + band
sp = pd.read_csv(R / 'extended/X1_spline_age_curve.csv')
ratio, lo, hi = (100 * np.exp(sp[c]) for c in ['effect_log', 'lo95', 'hi95'])
ages = np.arange(1, 21)
deck['age'] = {'ages': ages.tolist(), 'ratio': np.round(np.interp(ages, sp.age_years, ratio), 1).tolist()}
r10 = float(np.interp(10, sp.age_years, ratio))
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.fill_between(sp.age_years, 0, ratio, color=TEAL, alpha=0.22, lw=0)
ax.fill_between(sp.age_years, lo, hi, color=TEAL, alpha=0.35, lw=0, label='95% confidence band')
ax.plot(sp.age_years, ratio, color=TEAL, lw=2.4, label='B-spline estimate')
ax.scatter([10], [r10], color=ORANGE, zorder=4, s=40)
ax.annotate(f'10 years: {r10:.0f}% of a 1-year-old car', (10, r10), xytext=(11.2, r10 + 22), fontsize=10.5, color=TC(ORANGE),
            arrowprops=dict(arrowstyle='-', color=ORANGE, lw=1))
ax.set_xlim(0.5, 20); ax.set_ylim(0, 112); ax.set_xticks(range(1, 21, 2))
ax.set_xlabel('Vehicle age (years)'); ax.set_ylabel('Adjusted price relative to\na 1-year-old car (%)')
ax.legend(loc='upper right'); ygrid(ax); save(fig, 'fig06_age_price_area.png')

# ---------------------------------------------------------------- fig07 forest plot
br = pd.read_csv(R / 'extended/X1_brand_OLS_HC3.csv')
top = br.nlargest(7, 'n_train')
sel = pd.concat([top, br[br.brand == 24]]).sort_values('annual_association_pct')
fig, ax = plt.subplots(figsize=(5.6, 3.9))
y = np.arange(len(sel))[::-1]
for yi, (_, r) in zip(y, sel.iterrows()):
    c = ORANGE if r.brand == 24 else TEAL
    ax.plot([r.annual_lo95_pct, r.annual_hi95_pct], [yi, yi], color=c, lw=2.2, solid_capstyle='round')
    ax.scatter(r.annual_association_pct, yi, s=34 + r.n_train / 250, color=c, zorder=3, edgecolor='white', lw=1)
    ax.text(r.annual_hi95_pct + 0.25, yi, f'{r.annual_association_pct:+.1f}%'.replace('-', '−'), va='center', fontsize=10.5, color=TC(c))
ax.axvline(0, color=SLATE, lw=1, ls='--')
ax.set_yticks(y); ax.set_yticklabels([f'Brand {int(b)}  (n = {int(n):,})' for b, n in zip(sel.brand, sel.n_train)], fontsize=11, color=TC(INK))
ax.tick_params(axis='y', length=0)
ax.set_xlim(-16, 2.2); ax.set_xticks(range(-16, 1, 2)); ax.set_xlabel('Price association per extra year of age (%)\npoint = estimate, line = HC3 95% CI, dot size = listings')
xgrid(ax); save(fig, 'fig07_brand_age_forest.png')

# ---------------------------------------------------------------- fig08 line + band
lc = pd.read_csv(R / 'extended/X2_learning_repeat_summary.csv')
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for m, lab, c in [('LightGBM (raw price, full features)', 'LightGBM · raw price · all features', ORANGE),
                  ('Ridge_log_v', 'Ridge regression · log price', TEAL)]:
    d = lc[lc.model == m]
    ax.fill_between(d.n_train, d.RMSE_min, d.RMSE_max, color=c, alpha=0.18, lw=0)
    ax.plot(d.n_train, d.RMSE_mean, marker='o', ms=5, lw=2.2, color=c, label=lab)
    ax.text(d.n_train.iloc[-1] * 1.08, d.RMSE_mean.iloc[-1], f'{d.RMSE_mean.iloc[-1]:,.0f}', va='center', color=TC(c), fontsize=10.5, fontweight='bold')
ax.set_xscale('log'); ax.set_xticks([1000, 2000, 5000, 10000, 20000, 40000, 72000])
ax.set_xticklabels(['1k', '2k', '5k', '10k', '20k', '40k', '72k']); ax.set_xlim(850, 105000)
ax.set_xlabel('Training listings (log scale; same 18,000-car validation set)')
ax.set_ylabel('Validation RMSE'); ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
ax.legend(loc='upper right', title='line = mean of 3 seeds, band = min–max', title_fontsize=9.5)
ygrid(ax); save(fig, 'fig08_learning_curve_line.png')

# ---------------------------------------------------------------- fig09 bubble scatter
x3 = pd.read_csv(R / 'extended/X3_discrepancy_by_segment.csv')
x3s = json.loads((R / 'extended/X3_summary.json').read_text())
lab = {'damage code 1': 'Damage code 1', 'damage not reported': 'Damage not reported', 'power missing (0)': 'Power recorded as 0',
       'registration month unknown': 'Reg. month unknown', 'fuel type unknown': 'Fuel type unknown', 'age 0-3 years': 'Age 0–3 years',
       'age > 15 years': 'Age > 15 years', 'predicted price > 20,000': 'Predicted price > 20,000'}
pos = {'Predicted price > 20,000': (12, 0, 'left'), 'Damage code 1': (0, -15, 'center'), 'Damage not reported': (14, -12, 'left'),
       'Power recorded as 0': (12, 4, 'left'), 'Age 0–3 years': (2, 18, 'left'), 'Fuel type unknown': (-12, 10, 'right'),
       'Reg. month unknown': (-2, -17, 'right'), 'Age > 15 years': (-16, 0, 'right')}
fig, ax = plt.subplots(figsize=(6.2, 4.4))
bx, ay = x3s['below_pct'], x3s['above_pct']
ax.axvline(bx, color=SLATE, ls='--', lw=1); ax.axhline(ay, color=SLATE, ls='--', lw=1)
ax.text(bx + 0.05, 2.75, f'all cars {bx:.1f}%', color=TC(SLATE), fontsize=10)
ax.text(7.95, ay + 0.12, f'all cars {ay:.1f}%', color=TC(SLATE), fontsize=10, ha='right')
for _, r in x3.iterrows():
    n = lab[r.segment]; hot = n in ('Predicted price > 20,000', 'Damage code 1')
    ax.scatter(r.below_pct, r.above_pct, s=40 + r.n / 40, color=ORANGE if hot else TEAL, alpha=.85, edgecolor='white', lw=1, zorder=3)
    dx, dy, h = pos[n]
    ax.annotate(n, (r.below_pct, r.above_pct), xytext=(dx, dy), textcoords='offset points', fontsize=11, color=TC(INK), ha=h, va='center',
                fontweight='bold' if hot else 'normal')
ax.set_xlim(2.5, 8.0); ax.set_ylim(2.5, 11.5)
ax.set_xlabel('Cars priced BELOW their 90% interval (%)'); ax.set_ylabel('Cars priced ABOVE their 90% interval (%)')
ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
save(fig, 'fig09_interval_outside_bubble.png')

# ---------------------------------------------------------------- fig10 heatmap
vc = pd.read_csv(R / 'extended/X4_vfeature_correlations.csv').set_index('v_feature')
vc = vc.reindex(vc.price.abs().sort_values(ascending=False).index)
deck['vcorr'] = {k: [round(float(v), 2) for v in row] for k, row in vc.head(8).iterrows()}
cmap = LinearSegmentedColormap.from_list('tw', [ORANGE, '#FFFFFF', TEAL])
fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.imshow(vc.values, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
for i in range(vc.shape[0]):
    for j in range(vc.shape[1]):
        v = vc.values[i, j]
        ax.text(j, i, f'{v:+.2f}'.replace('-', '−'), ha='center', va='center', fontsize=10, color=TC('white' if abs(v) >= 0.55 else INK),
                fontweight='bold' if abs(v) >= 0.6 else 'normal')
ax.set_xticks(range(5)); ax.set_xticklabels(['Vehicle\nage', 'Kilometres\ndriven', 'Engine\npower', 'Brand median\nprice', 'Listing\nprice'], fontsize=10.5, color=TC(INK))
ax.xaxis.tick_top(); ax.tick_params(length=0)
ax.set_yticks(range(len(vc))); ax.set_yticklabels(vc.index, fontsize=10.5, color=TC(INK))
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, len(vc)), minor=True)
ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='minor', length=0)
ax.set_xlabel('Spearman correlation (teal = positive, orange = negative); rows sorted by |r| with listing price', fontsize=9.5)
save(fig, 'fig10_vfeature_corr_heatmap.png')

# ---------------------------------------------------------------- fig11 dumbbell
d2 = pd.read_csv(R / 'depth/D2_group_metrics.csv'); d2 = d2[d2.scenario == 'benchmark']
gl, gr = d2[d2.method == 'global'].set_index('group'), d2[d2.method == 'group'].set_index('group')
fig, ax = plt.subplots(figsize=(7.0, 4.3))
labels = ['Group 1\n(cheapest)', 'Group 2', 'Group 3', 'Group 4', 'Group 5\n(most expensive)']
ys = np.arange(5)[::-1]
ax.axvline(90, color=SLATE, ls='--', lw=1.2, zorder=1)
ax.text(90.05, -0.5, '90% target', ha='left', va='bottom', color=TC(SLATE), fontsize=11)
for k, yv in zip(range(1, 6), ys):
    g1, g2 = gl.loc[k, 'coverage'] * 100, gr.loc[k, 'coverage'] * 100
    ax.plot([g1, g2], [yv, yv], color=GREY, lw=3, zorder=2, solid_capstyle='round')
    ax.errorbar(g1, yv + 0.13, xerr=[[g1 - gl.loc[k, 'CI95_low'] * 100], [gl.loc[k, 'CI95_high'] * 100 - g1]], fmt='none', ecolor=ORANGE, alpha=.45, lw=1.2, capsize=2)
    ax.errorbar(g2, yv - 0.13, xerr=[[g2 - gr.loc[k, 'CI95_low'] * 100], [gr.loc[k, 'CI95_high'] * 100 - g2]], fmt='none', ecolor=TEAL, alpha=.45, lw=1.2, capsize=2)
    ax.scatter(g1, yv, s=110, color=ORANGE, zorder=3, edgecolor='white', lw=1.2)
    ax.scatter(g2, yv, s=110, color=TEAL, zorder=3, edgecolor='white', lw=1.2)
ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=12, color=TC(INK))
ax.set_xlim(87.5, 92.5); ax.set_ylim(-0.6, 4.75)
ax.set_xlabel('Benchmark cars whose true price is inside the 90% interval (%)', fontsize=11.5)
xgrid(ax); ax.tick_params(axis='y', length=0)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=ORANGE, ms=9, label='Global CQR: one correction for all cars (final model)'),
                   Line2D([], [], marker='o', ls='', color=TEAL, ms=9, label='Group-wise CQR: one correction per price group')],
          loc='upper center', bbox_to_anchor=(0.42, -0.17), ncol=1, fontsize=11.5)
save(fig, 'fig11_interval_coverage_dumbbell.png')

if not BLACK_TEXT:
    (OUT / 'deck_data.json').write_text(json.dumps(deck, indent=1), encoding='utf-8')
print('figure set complete:', len(list(OUT.glob('fig*.png'))), 'figures')
if not BLACK_TEXT:  # also write the black-text set used by the appendix
    import subprocess, sys
    subprocess.run([sys.executable, __file__], env={**os.environ, 'FIG_BLACK_TEXT': '1'}, check=True)
