"""Full-data, corrected adaptation of the new member's approach.

Uses the original 60/20/20 split. CV/model selection is confined to the 60%.
The 20% validation set is reserved for conformal calibration. The final 20%
is a reused internal benchmark (already examined by the original project).
No supplied model/prediction pickle is loaded.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('WATERMASTER_RUN_ROOT', str(PROJECT)))
sys.path.insert(0, str(PROJECT))
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=PROJECT/'data/raw/used_car_train_20200313.csv')
parser.add_argument('--deps', type=Path)
parser.add_argument('--threads', type=int, default=4)
args = parser.parse_args()
if args.deps:
    sys.path.insert(0, str(args.deps.resolve()))
os.environ['OMP_NUM_THREADS'] = str(args.threads)
os.environ['OPENBLAS_NUM_THREADS'] = str(args.threads)
os.environ['MKL_NUM_THREADS'] = str(args.threads)
os.environ['MPLCONFIGDIR'] = str(ROOT / 'logs' / 'core' / 'matplotlib-cache')
import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from threadpoolctl import threadpool_limits
from src.clean import clean, V_COLS
from src.features import FeatureBuilder, add_time_features, group_of
from legacy_src.design import Designer

SEED = 20261026
R = ROOT / 'results' / 'core'
M = ROOT / 'models' / 'core'
for d in (R, M):
    d.mkdir(parents=True,exist_ok=True)
START = time.time()

def log(message):
    print(f'[{(time.time()-START)/60:.1f} min] {message}', flush=True)

def dump(obj, name):
    (R / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return {'RMSE': float(np.sqrt(np.mean(e**2))), 'MAE': float(np.mean(abs(e))),
            'R2_price': float(1-np.sum(e**2)/np.sum((y-np.mean(y))**2)),
            'MedAPE_pct': float(np.median(abs(e)/np.maximum(y,1))*100)}

def to_price(p, target):
    return np.maximum(np.expm1(np.clip(p, 0, 14)) if target == 'log' else p, 0)

ALL = ('G1','G2','G3','G4','G5')
NO_V = ('G1','G2','G3','G4')
NO_TE = ('G1','G2','G4','G5')
CAT = ['bodyType','fuelType','gearbox','notRepairedDamage','brand','model']
TREE_CONFIG = dict(learning_rate=.05, num_leaves=63, min_child_samples=30,
    colsample_bytree=.8, subsample=.85, subsample_freq=1, reg_lambda=1.,
    random_state=SEED, n_jobs=args.threads, verbosity=-1,
    deterministic=True, force_col_wise=True)
SPECS = {
    'Ridge_raw_v': ('linear','raw',True,False),
    'Ridge_log_v': ('linear','log',True,False),
    'Ridge_log_no_v': ('linear','log',False,False),
    'Spline_log_v': ('linear','log',True,True),
    'LightGBM_log_all': ('tree','log',ALL),
    'LightGBM_raw_all': ('tree','raw',ALL),
    'LightGBM_log_no_v': ('tree','log',NO_V),
    'LightGBM_log_no_TE': ('tree','log',NO_TE),
}
dump({'seed':SEED,'selection_metric':'RMSE','split':[90000,30000,30000],
      'cv_folds':5,'max_trees':1400,'inner_early_stopping_fraction':.1,
      'tree_params':TREE_CONFIG,'specifications':SPECS,
      'evaluation_note':'Original test split is reused, not a new untouched external sample.',
      'no_original_caches_loaded':True}, 'protocol_before_run.json')

raw = pd.read_csv(args.data, sep=' ')
assert raw.shape == (150000,31), raw.shape
assert raw.SaleID.is_unique and raw.price.notna().all()
df = clean(raw, verbose=False).reset_index(drop=True)
order = np.random.default_rng(SEED).permutation(len(raw))
itr, ical, ite = order[:90000], order[90000:120000], order[120000:]
assert not set(itr) & set(ical) and not set(itr) & set(ite) and not set(ical) & set(ite)
train, cal, test = df.iloc[itr], df.iloc[ical], df.iloc[ite]
np.savez_compressed(R/'split_indices.npz', train=itr, calibration=ical, test=ite)
data_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
dump({'file':args.data.name,'sha256':data_hash,'shape':list(raw.shape),
      'cleaning':df.attrs.get('clean_log',{}),'price_min':int(raw.price.min()),
      'price_max':int(raw.price.max()),'python':sys.version,
      'packages':{n:importlib.metadata.version(n) for n in
                  ['numpy','pandas','scipy','scikit-learn','lightgbm','matplotlib','statsmodels','patsy']}},
     'data_environment.json')
log('Data loaded: 90,000 training / 30,000 calibration / 30,000 benchmark.')

def linear_frame(d):
    a = add_time_features(d)
    out = pd.DataFrame({'age_years':a.age_years,'kilometer':d.kilometer,
        'log_power':np.log1p(d.power),'power_missing':d.power.isna().astype(int),
        'damage_code_1':(d.notRepairedDamage == 1).astype(int),
        'damage_missing':d.notRepairedDamage.isna().astype(int)}, index=d.index)
    for c in ['gearbox','bodyType','fuelType','brand']:
        out[c] = d[c].fillna(-1).astype(str)
    return pd.concat([out,d[V_COLS]],axis=1)

def linear_model(use_v, splines):
    nums = ['age_years','kilometer','log_power','power_missing','damage_code_1','damage_missing']
    if use_v: nums += V_COLS
    transform = [('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['gearbox','bodyType','fuelType','brand'])]
    if splines:
        transform.append(('spline',make_pipeline(SimpleImputer(strategy='median'),
            SplineTransformer(n_knots=8,degree=3,extrapolation='linear')),
            ['age_years','kilometer','log_power']))
    return make_pipeline(ColumnTransformer(transform),Ridge(alpha=1.0))

def matrices(a, b, groups):
    fb = FeatureBuilder(groups, seed=SEED)
    xa = fb.fit_transform(a)
    xb = fb.transform(b)
    assert 'price' not in xa and 'SaleID' not in xa
    return fb, xa, xb

def choose_iterations(xa, xb, ya, yb, objective='regression', alpha=None):
    extra = {} if alpha is None else {'alpha':alpha}
    model = lgb.LGBMRegressor(n_estimators=1400, objective=objective, **TREE_CONFIG, **extra)
    model.fit(xa,ya,eval_set=[(xb,yb)],categorical_feature=CAT,
              callbacks=[lgb.early_stopping(100,verbose=False)])
    return int(model.best_iteration_ or 1400)

def fit_tree(x, y, n, objective='regression', alpha=None):
    extra = {} if alpha is None else {'alpha':alpha}
    return lgb.LGBMRegressor(n_estimators=n, objective=objective, **TREE_CONFIG, **extra).fit(x,y,categorical_feature=CAT)

# Every inner split is made BEFORE fitting FeatureBuilder. The inner validation
# labels cannot enter inner-train target encodings. Refit all outer-train rows.
folds = list(KFold(5,shuffle=True,random_state=SEED).split(train))
oof = {name:np.full(len(train),np.nan) for name in SPECS}
cv_rows = []
for k,(a,b) in enumerate(folds):
    tr, va = train.iloc[a], train.iloc[b]
    ia, ib = train_test_split(np.arange(len(tr)),test_size=.1,random_state=SEED)
    for name,spec in SPECS.items():
        family, target = spec[:2]
        y = np.log1p(tr.price.values) if target == 'log' else tr.price.values
        if family == 'linear':
            with threadpool_limits(limits=args.threads):
                model = linear_model(spec[2],spec[3]).fit(linear_frame(tr),y)
                p = to_price(model.predict(linear_frame(va)),target)
            n = None
        else:
            groups = spec[2]
            _, xi, xe = matrices(tr.iloc[ia],tr.iloc[ib],groups)
            n = choose_iterations(xi,xe,y[ia],y[ib])
            del xi,xe
            _, xt, xv = matrices(tr,va,groups)
            model = fit_tree(xt,y,n)
            p = to_price(model.predict(xv),target)
            del xt,xv
        oof[name][b] = p
        row = {'model':name,'fold':k+1,'n_trees':n,**metrics(va.price.values,p)}
        cv_rows.append(row)
        pd.DataFrame(cv_rows).to_csv(R/'cv_by_fold.csv',index=False)
        log(f'CV {k+1}/5 {name}: RMSE {row["RMSE"]:.1f}; MAE {row["MAE"]:.1f}; trees {n}')
        del model

cv = pd.DataFrame(cv_rows)
summary = cv.groupby('model').agg(RMSE_cv=('RMSE','mean'),RMSE_sd=('RMSE','std'),
    MAE_cv=('MAE','mean'),MAE_sd=('MAE','std')).reset_index().sort_values('RMSE_cv')
summary.to_csv(R/'cv_summary.csv',index=False)
best = summary.iloc[0]['model']
mae_best = summary.sort_values('MAE_cv').iloc[0]['model']
iterations = {name:int(np.median(cv.loc[cv.model==name,'n_trees'])) for name,spec in SPECS.items() if spec[0]=='tree'}
dump({'selected_by_RMSE':best,'MAE_best_secondary':mae_best,'final_iterations':iterations,
      'selection_data':'Five-fold CV within original 90,000 training rows only',
      'frozen_before_calibration_and_test_scoring':True}, 'frozen_selection.json')
np.savez_compressed(R/'oof_predictions.npz', y=train.price.values, **oof)
log(f'FROZEN: RMSE-selected {best}; MAE secondary winner {mae_best}')

pred_test, pred_cal, fitted = {}, {}, {}
for name,spec in SPECS.items():
    family,target = spec[:2]
    y = np.log1p(train.price.values) if target=='log' else train.price.values
    if family=='linear':
        with threadpool_limits(limits=args.threads):
            model = linear_model(spec[2],spec[3]).fit(linear_frame(train),y)
            pred_test[name] = to_price(model.predict(linear_frame(test)),target)
            pred_cal[name] = to_price(model.predict(linear_frame(cal)),target)
        fb = None
    else:
        fb, xt, xv = matrices(train,test,spec[2])
        model = fit_tree(xt,y,iterations[name])
        pred_test[name] = to_price(model.predict(xv),target)
        pred_cal[name] = to_price(model.predict(fb.transform(cal)),target)
        model.booster_.save_model(str(M/f'{name}.txt'))
        joblib.dump(fb,M/f'{name}_features.joblib')
        del xt,xv
    fitted[name] = (model,fb)
    if family=='linear': joblib.dump(model,M/f'{name}.joblib')
    log(f'Final fit complete: {name}')

# Refit the exact old KNN specification on the same rows and sub-sample seed.
legacy = Designer()
legacy_train = legacy.fit_transform(raw.iloc[itr])
legacy_test = legacy.transform(raw.iloc[ite])
legacy_cal = legacy.transform(raw.iloc[ical])
take = np.random.default_rng(SEED).choice(len(itr),size=20000,replace=False)
knn = KNeighborsRegressor(n_neighbors=5,algorithm='ball_tree',n_jobs=args.threads)
knn.fit(legacy.columns(legacy_train,'knn_full')[take],raw.price.iloc[itr].values[take])
pred_test['Original_KNN_k5'] = knn.predict(legacy.columns(legacy_test,'knn_full'))
pred_cal['Original_KNN_k5'] = knn.predict(legacy.columns(legacy_cal,'knn_full'))
with threadpool_limits(limits=args.threads):
    poly = LinearRegression().fit(legacy.columns(legacy_train,'poly_full'),raw.price.iloc[itr])
    pred_test['Original_poly_full'] = poly.predict(legacy.columns(legacy_test,'poly_full'))
    pred_cal['Original_poly_full'] = poly.predict(legacy.columns(legacy_cal,'poly_full'))
joblib.dump(legacy,M/'Original_baseline_transform.joblib')
joblib.dump(knn,M/'Original_KNN_k5.joblib')
joblib.dump(poly,M/'Original_poly_full.joblib')
del legacy_train,legacy_test,legacy_cal
log('Original KNN and polynomial baselines refitted.')

rows=[]
for name,p in pred_test.items():
    rows.append({'model':name,'selected_before_test':name==best,**metrics(test.price.values,p)})
test_table = pd.DataFrame(rows).sort_values('RMSE')
test_table.to_csv(R/'test_metrics.csv',index=False)
pd.DataFrame([{'model':n,**metrics(cal.price.values,p)} for n,p in pred_cal.items()]).to_csv(R/'calibration_metrics_descriptive.csv',index=False)
pd.DataFrame({'SaleID':test.SaleID.values,'price':test.price.values,**pred_test}).to_csv(R/'test_predictions.csv',index=False)
log('Final benchmark results:\n'+test_table.to_string(index=False))

# CQR hyperparameters and iteration counts are selected exclusively inside
# proper training; calibration rows have never entered any tuning or encoding.
qt, qv = train_test_split(np.arange(len(train)),test_size=.1,random_state=SEED)
_, xi, xe = matrices(train.iloc[qt],train.iloc[qv],ALL)
yi = np.log1p(train.price.values)
fbq, xfull, xte = matrices(train,test,ALL)
xcal = fbq.transform(cal)
qpred={}
for alpha in (.05,.95):
    n = choose_iterations(xi,xe,yi[qt],yi[qv],objective='quantile',alpha=alpha)
    m = fit_tree(xfull,yi,n,objective='quantile',alpha=alpha)
    qpred[alpha]=(m.predict(xcal),m.predict(xte))
    m.booster_.save_model(str(M/f'quantile_{alpha}.txt'))
    log(f'Quantile {alpha}: {n} trees')
joblib.dump(fbq,M/'quantile_features.joblib')
lo_c,hi_c = np.minimum(qpred[.05][0],qpred[.95][0]),np.maximum(qpred[.05][0],qpred[.95][0])
lo_t,hi_t = np.minimum(qpred[.05][1],qpred[.95][1]),np.maximum(qpred[.05][1],qpred[.95][1])

def cq(scores,alpha=.1):
    k=int(np.ceil((len(scores)+1)*(1-alpha)))
    return float(np.partition(scores,k-1)[k-1]) if k <= len(scores) else float('inf')

pcal,ptest=pred_cal[best],pred_test[best]
qabs=cq(np.abs(cal.price.values-pcal))
qlog=cq(np.abs(np.log1p(cal.price.values)-np.log1p(pcal)))
qcqr=cq(np.maximum(lo_c-np.log1p(cal.price.values),np.log1p(cal.price.values)-hi_c))
intervals={
    'Absolute conformal':(np.maximum(ptest-qabs,0),ptest+qabs),
    'Log conformal':(to_price(np.log1p(ptest)-qlog,'log'),to_price(np.log1p(ptest)+qlog,'log')),
    'Uncalibrated quantiles':(to_price(lo_t,'log'),to_price(hi_t,'log')),
    'CQR':(to_price(lo_t-qcqr,'log'),to_price(hi_t+qcqr,'log')),
}
int_rows=[]
conditional=[]
bands=pd.qcut(ptest,5,labels=['Q1','Q2','Q3','Q4','Q5'])
for name,(lo,hi) in intervals.items():
    cover=(test.price.values>=lo)&(test.price.values<=hi)
    int_rows.append({'method':name,'nominal':.9,'coverage':cover.mean(),'mean_width':np.mean(hi-lo),'median_width':np.median(hi-lo)})
    for q in ['Q1','Q2','Q3','Q4','Q5']:
        mask=np.asarray(bands==q)
        conditional.append({'method':name,'predicted_price_quintile':q,'n':int(mask.sum()),'coverage':cover[mask].mean(),'median_width':np.median((hi-lo)[mask])})
pd.DataFrame(int_rows).to_csv(R/'prediction_intervals.csv',index=False)
pd.DataFrame(conditional).to_csv(R/'interval_conditional.csv',index=False)
pd.DataFrame({'SaleID':test.SaleID.values,'price':test.price.values,'point':ptest,
    'CQR_lower':intervals['CQR'][0],'CQR_upper':intervals['CQR'][1]}).to_csv(R/'test_intervals.csv',index=False)
dump({'point_model':best,'absolute_q':qabs,'log_q':qlog,'CQR_q':qcqr,
      'proper_training_n':len(train),'calibration_n':len(cal),'benchmark_n':len(test)},'interval_calibration.json')

# Practical effect size and bootstrap uncertainty, conditional on this fitted
# pair of models. This is not a repeat-sampling CI over model training datasets.
y=test.price.values
rng=np.random.default_rng(SEED)
new_e=pred_test[best]-y
old_e=pred_test['Original_KNN_k5']-y
boot=[]
for _ in range(1000):
    ix=rng.integers(0,len(y),len(y))
    boot.append((np.mean(abs(new_e[ix]))-np.mean(abs(old_e[ix])),
                 np.sqrt(np.mean(new_e[ix]**2))-np.sqrt(np.mean(old_e[ix]**2))))
boot=np.asarray(boot)
dump({'models':[best,'Original_KNN_k5'],'difference':'new minus original; negative is improvement',
      'MAE_difference':float(np.mean(abs(new_e))-np.mean(abs(old_e))),
      'MAE_difference_CI95':np.quantile(boot[:,0],[.025,.975]).tolist(),
      'RMSE_difference':float(np.sqrt(np.mean(new_e**2))-np.sqrt(np.mean(old_e**2))),
      'RMSE_difference_CI95':np.quantile(boot[:,1],[.025,.975]).tolist(),
      'bootstrap_replicates':1000,'scope':'conditional on fitted models; reused benchmark'},'paired_bootstrap.json')

# Keep the original RQ3: report the selected model's weaknesses by car type.
err=test.copy()
err['age_years']=add_time_features(test).age_years
err['price_quartile']=pd.cut(test.price,[-np.inf,*np.quantile(train.price,[.25,.5,.75]),np.inf],labels=['Q1','Q2','Q3','Q4'])
err['age_band']=pd.cut(err.age_years,[-np.inf,3,6,9,12,15,np.inf]).astype(str)
err['power_band']=pd.cut(err.power,[-np.inf,60,100,160,600,np.inf]).astype(str)
err['abs_error']=abs(new_e)
err['squared_error']=new_e**2
slices=[]
for dim in ['price_quartile','age_band','brand','bodyType','kilometer','power_band']:
    g=err.groupby(dim,dropna=False,observed=True).agg(n=('abs_error','size'),MAE=('abs_error','mean'),MSE=('squared_error','mean'))
    g['RMSE']=np.sqrt(g.pop('MSE'))
    g=g.reset_index().rename(columns={dim:'level'}).assign(dimension=dim)
    g['level']=g.level.astype(str)
    slices.append(g)
pd.concat(slices).to_csv(R/'error_slices.csv',index=False)
err.assign(prediction=ptest).sort_values('abs_error',ascending=False).head(50)[['SaleID','price','prediction','abs_error','brand','bodyType','power','kilometer','age_years']].to_csv(R/'largest_50_errors.csv',index=False)

# TreeSHAP directly from LightGBM, without extra SHAP package; effects refer
# to the model output scale and are descriptive, never causal.
if SPECS[best][0]=='tree':
    model,fb=fitted[best]
    ss=np.random.default_rng(SEED).choice(len(test),2000,replace=False)
    x=fb.transform(test.iloc[ss])
    contributions=model.booster_.predict(x,pred_contrib=True)
    assert np.allclose(contributions.sum(axis=1),model.predict(x),rtol=1e-6,atol=1e-6)
    importance=pd.DataFrame({'feature':x.columns,'mean_abs_SHAP':abs(contributions[:,:-1]).mean(axis=0)})
    importance['group']=importance.feature.map(group_of)
    importance.sort_values('mean_abs_SHAP',ascending=False).to_csv(R/'shap_importance.csv',index=False)

# Figures are produced centrally by scripts/final_figures.py.
iv=pd.DataFrame(int_rows)
dump({'status':'completed','elapsed_minutes':(time.time()-START)/60,'selected_model':best,
      'n_rows':len(raw),'cv_folds':5,'all_oof_finite':all(np.isfinite(v).all() for v in oof.values())},'completion.json')
log('ALL ANALYSES COMPLETED')
