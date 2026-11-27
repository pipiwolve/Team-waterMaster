"""Extended research questions added for the presentation (waterMaster, DSC5001).

All four analyses reuse the frozen project protocol: seed 20261026, the saved
90,000 / 30,000 / 30,000 split (results/core/split_indices.npz) and the saved
models. Nothing here selects or re-tunes a model on the 30,000-row benchmark.

X1  Cross-sectional adjusted age association (training rows only)
    a. B-spline regression of log1p(price) on age with HC3 errors and the same
       non-v controls as scripts/age_association.py -> curve with 95% CI.
    b. Accumulated local effects (ALE) of age from the saved LightGBM_log_no_v
       model: registration dates are moved and ALL features rebuilt.
    c. Brand heterogeneity: linear mixed model (random brand intercept and age
       slope) on a 30,000-row brand-stratified sample of the training rows;
       LR test, brand premium vs. depreciation, value half-life.
X2  Value of data: learning curves of LightGBM (raw price, full features,
    frozen TREE_CONFIG) and the Ridge_log_v baseline. Training subsamples come
    from 72,000 training rows; evaluation on a fixed 18,000-row slice of the
    TRAINING rows (the benchmark is not used).
X3  Out-of-interval discrepancy screen on the benchmark: listings whose price lies outside the
    saved 90% CQR interval (results/core/test_intervals.csv), by segment.
    Segments use attributes or the PREDICTED price only (not the true price).
X4  Associations of the anonymous block: Spearman correlations of v_0..v_14 with known
    attributes, and the numerical rank of the standardised block (training rows).

Outputs: results/extended/*.csv|json
Run from the project root:  python scripts/extended_research.py --threads 4
"""
from __future__ import annotations
import argparse
import os
import json
import sys
import time
import warnings
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(os.environ.get('WATERMASTER_RUN_ROOT', str(PROJECT)))
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=PROJECT / 'data/raw/used_car_train_20200313.csv')
parser.add_argument('--threads', type=int, default=4)
args = parser.parse_args()
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = str(args.threads)

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clean import clean, V_COLS
from src.features import FeatureBuilder, add_time_features

# Diagnostic warnings are retained; mixed-model warnings are recorded per optimiser.
SEED = 20261026
OUT = ROOT / 'results' / 'extended'
OUT.mkdir(parents=True, exist_ok=True)
START = time.time()


def log(msg):
    print(f'[{(time.time() - START) / 60:.1f} min] {msg}', flush=True)


def dump(obj, name):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float), encoding='utf-8')


def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return {'RMSE': float(np.sqrt(np.mean(e ** 2))), 'MAE': float(np.mean(np.abs(e))),
            'MedAPE_pct': float(np.median(np.abs(e) / np.maximum(y, 1)) * 100)}


# Frozen tree configuration, identical to scripts/train_evaluate.py
CAT = ['bodyType', 'fuelType', 'gearbox', 'notRepairedDamage', 'brand', 'model']
TREE_CONFIG = dict(learning_rate=.05, num_leaves=63, min_child_samples=30, colsample_bytree=.8,
                   subsample=.85, subsample_freq=1, reg_lambda=1., random_state=SEED,
                   n_jobs=args.threads, verbosity=-1, deterministic=True, force_col_wise=True)

raw = pd.read_csv(args.data, sep=' ')
assert raw.shape == (150000, 31)
df = clean(raw, verbose=False).reset_index(drop=True)
split = np.load(ROOT / 'results/core/split_indices.npz')
train, test = df.iloc[split['train']], df.iloc[split['test']]
log('data loaded; saved split reused')

# ===========================================================================
# X1a  B-spline age curve with HC3 errors (training rows, no v-features)
# ===========================================================================
t = add_time_features(train)
A = pd.DataFrame({'log_price': np.log1p(train.price.values), 'age': t.age_years.values,
                  'kilometer': train.kilometer.values, 'log_power': np.log1p(train.power.values),
                  'power_missing': train.power.isna().astype(int).values,
                  'damage_code1': (train.notRepairedDamage == 1).astype(int).values,
                  'damage_missing': train.notRepairedDamage.isna().astype(int).values,
                  'gearbox': train.gearbox.fillna(-1).astype(int).astype(str).values,
                  'bodyType': train.bodyType.fillna(-1).astype(int).astype(str).values,
                  'fuelType': train.fuelType.fillna(-1).astype(int).astype(str).values,
                  'brand': train.brand.astype(str).values}).dropna(subset=['age'])
A['log_power'] = A['log_power'].fillna(A['log_power'].median())
controls = ('kilometer + log_power + power_missing + damage_code1 + damage_missing + '
            'C(gearbox) + C(bodyType) + C(fuelType) + C(brand)')
yy, XX = patsy.dmatrices(f'log_price ~ bs(age, df=7) + {controls}', A, return_type='dataframe')
gam = sm.OLS(yy, XX).fit(cov_type='HC3')
grid = np.linspace(0.5, min(20.0, np.percentile(A.age, 99)), 60)
base = A.iloc[[0]]
G = pd.concat([base] * len(grid), ignore_index=True)
G['age'] = grid
Rf = base.copy()
Rf['age'] = 1.0
Xg = np.asarray(patsy.build_design_matrices([XX.design_info], G)[0])
Xr = np.asarray(patsy.build_design_matrices([XX.design_info], Rf)[0])
D = Xg - Xr                                   # effect relative to a 1-year-old car
eff = D @ gam.params.values
se = np.sqrt(np.einsum('ij,jk,ik->i', D, gam.cov_params().values, D))
curve = pd.DataFrame({'age_years': grid, 'effect_log': eff, 'lo95': eff - 1.96 * se, 'hi95': eff + 1.96 * se})
curve.to_csv(OUT / 'X1_spline_age_curve.csv', index=False)
yearly = [{'from_age': a, 'to_age': a + 1, 'depreciation_pct':
           100 * -np.expm1(np.interp(a + 1, grid, eff) - np.interp(a, grid, eff))} for a in range(1, int(grid.max()))]
pd.DataFrame(yearly).to_csv(OUT / 'X1_spline_yearly_depreciation.csv', index=False)
log('X1a spline curve done')

# ===========================================================================
# X1b  ALE of age from the saved LightGBM_log_no_v model
# ===========================================================================
fb_nov = joblib.load(ROOT / 'models/core/LightGBM_log_no_v_features.joblib')
m_nov = lgb.Booster(model_file=str(ROOT / 'models/core/LightGBM_log_no_v.txt'))


def predict_at_age(cars, age):
    c = cars.copy()
    c['reg_dt'] = c['creat_dt'] - pd.to_timedelta(np.asarray(age) * 365.25, unit='D')
    c['regDate_month_missing'] = 0
    return m_nov.predict(fb_nov.transform(c), num_threads=args.threads)


cars = train.sample(8000, random_state=SEED)
cage = add_time_features(cars).age_years.values
edges = np.r_[0.5, np.arange(1.0, 20.01, 1.0)]
local = []
for lo, hi in zip(edges[:-1], edges[1:]):
    inb = cars[(cage > lo) & (cage <= hi)]
    local.append(0.0 if len(inb) == 0 else float(np.mean(predict_at_age(inb, hi) - predict_at_age(inb, lo))))
ale = np.r_[0.0, np.cumsum(local)]
ale = ale - np.interp(1.0, edges, ale)
pd.DataFrame({'age_years': edges, 'ale_effect_log': ale}).to_csv(OUT / 'X1_ale_age_curve.csv', index=False)
gi = np.interp(edges[1:], grid, eff)
agree = float(np.corrcoef(gi, ale[1:])[0, 1])
log(f'X1b ALE done; correlation with spline curve {agree:.3f}')

# ===========================================================================
# X1c  Brand heterogeneity (mixed model on a brand-stratified 30k sample)
# ===========================================================================
S = A.groupby('brand').sample(frac=30000 / len(A), random_state=SEED)
S = S.assign(age_c=S.age - S.age.mean(), km_c=S.kilometer - S.kilometer.mean())
f_fix = ('log_price ~ age_c + km_c + log_power + power_missing + damage_code1 + damage_missing + '
         'C(gearbox) + C(bodyType) + C(fuelType)')


mixed_diagnostics = []
def fit_mixed(**kw):
    """ML fits with explicit optimiser, warning and covariance diagnostics."""
    best = None
    label = 'intercept_slope' if kw else 'intercept'
    for meth in ['bfgs', 'lbfgs', 'powell']:
        rec = {'model': label, 'method': meth}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                r = smf.mixedlm(f_fix, S, groups=S['brand'], **kw).fit(reml=False, method=meth)
                rec.update(converged=bool(r.converged), llf=float(r.llf),
                           covariance_eigenvalues=np.linalg.eigvalsh(r.cov_re).tolist(),
                           finite_parameters=bool(np.isfinite(r.params).all()),
                           fixed_effects_se_finite=bool(np.isfinite(r.bse_fe).all()))
                if np.isfinite(r.llf) and r.converged and (best is None or r.llf > best.llf):
                    best = r
            except Exception as exc:
                rec['error'] = repr(exc)
            rec['warnings'] = [str(w.message) for w in caught]
        mixed_diagnostics.append(rec)
        dump(mixed_diagnostics, 'X1_mixed_diagnostics.json')
    if best is None:
        raise RuntimeError(f'No converged finite mixed model for {label}; see diagnostics')
    return best


mi, ms = fit_mixed(), fit_mixed(re_formula='~age_c')
lr = 2 * (ms.llf - mi.llf)
p_lr = 0.5 * stats.chi2.sf(lr, 1) + 0.5 * stats.chi2.sf(lr, 2)     # approximate boundary mixture; exploratory, not an exact finite-sample test
re = pd.DataFrame(ms.random_effects).T
re.columns = ['u_intercept', 'u_age']
re['n'] = S.brand.value_counts()
re['age_slope'] = ms.fe_params['age_c'] + re['u_age']
re['annual_depr_pct'] = 100 * -np.expm1(re['age_slope'])
re['price_premium_pct'] = 100 * np.expm1(re['u_intercept'])
# half-life is defined only for brands that actually lose value (negative age slope)
re['half_life_years'] = np.where(re['age_slope'] < 0, np.log(2) / -re['age_slope'], np.nan)
re.index.name = 'brand'
re = re.reset_index().sort_values('annual_depr_pct')
re['annual_association_pct'] = 100 * np.expm1(re['age_slope'])
re['reference_age_years'] = S.age.mean()
re.to_csv(OUT / 'X1_brand_depreciation.csv', index=False)
re.to_csv(OUT / 'X1_brand_age_association.csv', index=False)
big = re[re.n >= 100]
rho = big[['price_premium_pct', 'annual_depr_pct']].corr(method='spearman').iloc[0, 1]
x1 = {'spline_vs_ale_correlation': agree,
      'value_left_at_10y_spline_pct': float(100 * np.exp(np.interp(10, grid, eff))),
      'value_left_at_10y_ale_pct': float(100 * np.exp(np.interp(10, edges, ale))),
      'yearly_depr_min_pct': float(min(r['depreciation_pct'] for r in yearly)),
      'yearly_depr_max_pct': float(max(r['depreciation_pct'] for r in yearly)),
      'mixed_n': len(S), 'mixed_LR': float(lr), 'mixed_LR_p': float(p_lr),
      'mixed_fixed_annual_depr_pct': float(100 * -np.expm1(ms.fe_params['age_c'])),
      'sd_brand_age_slope': float(np.sqrt(ms.cov_re.iloc[1, 1])),
      'n_brands_n100': int(len(big)), 'spearman_premium_vs_depr': float(rho),
      'half_life_median': float(big.half_life_years.median()),
      'n_brands_no_depreciation': int((big.age_slope >= 0).sum()),
      'half_life_min': float(big.half_life_years.min()), 'half_life_max': float(big.half_life_years.max())}
x1['interpretation'] = 'Cross-sectional log(price+1) associations, not longitudinal depreciation. Historical depreciation/half-life field names retained for traceability. Curve correlation does not establish causality. LRT p is approximate and exploratory.'
x1['reference_age_years'] = float(S.age.mean())
x1['mixed_fixed_age_slope'] = float(ms.fe_params['age_c'])
dump(x1, 'X1_summary.json')
log(f'X1c mixed model done: {x1}')

# Added sensitivity and uncertainty checks use only the original training rows.
from research_extensions import age_sensitivity, learning_curves
age_sensitivity(A, S, re, cars, cage, edges, grid, eff, controls, fb_nov, m_nov, OUT, args.threads)
learning_curves(train, split['train'], OUT, args.threads)

# ===========================================================================
# X3  Out-of-interval discrepancy screen with the saved CQR intervals (benchmark rows)
# ===========================================================================
iv = pd.read_csv(ROOT / 'results/core/test_intervals.csv')
assert (iv.SaleID.values == test.SaleID.values).all()
h = test.reset_index(drop=True).assign(point=iv.point.values, lo=iv.CQR_lower.values, hi=iv.CQR_upper.values)
h['flag'] = np.where(h.price < h.lo, 'below', np.where(h.price > h.hi, 'above', 'inside'))
h['age_years'] = add_time_features(h).age_years.values
h[['SaleID', 'price', 'point', 'lo', 'hi', 'flag']].to_csv(OUT / 'X3_benchmark_flags.csv', index=False)
segs = {
    'damage code 1': h.notRepairedDamage == 1,
    'damage not reported': h.notRepairedDamage.isna(),
    'power missing (0)': h.power.isna(),
    'registration month unknown': h.regDate_month_missing == 1,
    'fuel type unknown': h.fuelType.isna(),
    'age 0-3 years': h.age_years <= 3,
    'age > 15 years': h.age_years > 15,
    'predicted price > 20,000': h.point > 20000,
}
bu, bo = (h.flag == 'below').mean(), (h.flag == 'above').mean()
srows = []
for name, mask in segs.items():
    s = h[mask]
    srows.append({'segment': name, 'n': int(len(s)),
                  'below_pct': 100 * (s.flag == 'below').mean(), 'above_pct': 100 * (s.flag == 'above').mean(),
                  'below_lift': (s.flag == 'below').mean() / bu, 'above_lift': (s.flag == 'above').mean() / bo})
pd.DataFrame(srows).to_csv(OUT / 'X3_mispricing_by_segment.csv', index=False)  # compatibility name only
pd.DataFrame(srows).to_csv(OUT / 'X3_discrepancy_by_segment.csv', index=False)
below, above = h[h.flag == 'below'], h[h.flag == 'above']
dump({'below_pct': 100 * bu, 'above_pct': 100 * bo, 'inside_pct': 100 * (h.flag == 'inside').mean(),
      'median_gap_below_pct': float(100 * np.median(1 - below.price / below.point)),
      'median_gap_above_pct': float(100 * np.median(above.price / above.point - 1)),
      'note': 'Model discrepancy, not proven market mispricing. Gaps are relative to point prediction. About 10% outside is expected by design; overlapping segments use attributes or predicted price only.'}, 'X3_summary.json')
log('X3 done')

# ===========================================================================
# X4  Associations of the anonymous block (training rows)
# ===========================================================================
known = pd.DataFrame({'age': t.age_years.values, 'km': train.kilometer.values, 'power': train.power.values,
                      'brand median training price': train.groupby('brand').price.transform('median').values,
                      'price': np.log1p(train.price.values)})
C = pd.concat([train[V_COLS].reset_index(drop=True), known], axis=1).corr(method='spearman').loc[V_COLS, known.columns]
C.reset_index().rename(columns={'index': 'v_feature'}).to_csv(OUT / 'X4_vfeature_correlations.csv', index=False)
Z = StandardScaler().fit_transform(train[V_COLS])
sv = np.linalg.svd(Z, compute_uv=False)
pd.DataFrame({'component': range(1, 16), 'singular_value': sv}).to_csv(OUT / 'X4_v_singular_values.csv', index=False)
dump({'rank_rel_tol_1e-6': int(np.sum(sv > 1e-6 * sv[0])), 'smallest_singular_values': sv[-3:].tolist(), 'rank_by_relative_tolerance': {str(tol): int(np.sum(sv > tol * sv[0])) for tol in [1e-3,1e-6,1e-9,1e-12]}, 'interpretation': 'Numerical rank depends on scale and tolerance; correlations do not identify feature semantics.'},
     'X4_summary.json')
log('X4 done. All extended outputs in results/extended/')
