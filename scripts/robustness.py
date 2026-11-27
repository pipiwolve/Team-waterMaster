"""Controlled comparisons, temporal robustness, and subgroup diagnostics."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
sys.path.insert(0,str(PROJECT))
ap=argparse.ArgumentParser()
ap.add_argument('--data',type=Path,default=PROJECT/'data/raw/used_car_train_20200313.csv')
ap.add_argument('--deps',type=Path)
ap.add_argument('--threads',type=int,default=4)
args=ap.parse_args()
if args.deps:sys.path.insert(0,str(args.deps.resolve()))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]=str(args.threads)
os.environ['MPLCONFIGDIR']=str(ROOT/'logs'/'robustness'/'matplotlib-cache')
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from scipy.stats import norm
from src.clean import clean
from src.features import FeatureBuilder,add_time_features
from legacy_src.design import Designer

R=ROOT/'results'/'robustness'; M=ROOT/'models'/'robustness'
for p in (R,M):p.mkdir(parents=True,exist_ok=True)
SEED=20261026
SUBSEEDS=[20261026,20261027,20261028]
TREES=1086
QUANTILE_TREES={.05:1379,.95:1094}
ALL=('G1','G2','G3','G4','G5')
CAT=['bodyType','fuelType','gearbox','notRepairedDamage','brand','model']
PARAMS=dict(learning_rate=.05,num_leaves=63,min_child_samples=30,
    colsample_bytree=.8,subsample=.85,subsample_freq=1,reg_lambda=1.,
    random_state=SEED,n_jobs=args.threads,verbosity=-1,deterministic=True,force_col_wise=True)
START=time.time()

def log(s):print(f'[{(time.time()-START)/60:.1f} min] {s}',flush=True)
def dump(obj,name):
    (R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p); e=p-y
    return dict(n=len(y),RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),
        MedAPE_pct=float(100*np.median(abs(e)/y)),WAPE_pct=float(100*np.sum(abs(e))/np.sum(y)),
        bias=float(np.mean(e)),R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)))
def fit_lgb(x,y,n=TREES,cat=None,objective='regression',alpha=None):
    extra={} if alpha is None else {'alpha':alpha}
    model=lgb.LGBMRegressor(n_estimators=n,objective=objective,**PARAMS,**extra)
    model.fit(x,y,categorical_feature=cat or [])
    return model
def pp(p):return np.maximum(np.asarray(p),0)
def expprice(p):return np.maximum(np.expm1(np.clip(p,0,14)),0)
def feature_fit(tr,others):
    fb=FeatureBuilder(ALL,seed=SEED)
    xt=fb.fit_transform(tr)
    return fb,xt,[fb.transform(o) for o in others]

raw=pd.read_csv(args.data,sep=' ')
assert raw.shape==(150000,31) and raw.SaleID.is_unique
df=clean(raw,verbose=False).reset_index(drop=True)
order=np.random.default_rng(SEED).permutation(len(df))
itr,ica,ite=order[:90000],order[90000:120000],order[120000:]
train,cal,test=df.iloc[itr],df.iloc[ica],df.iloc[ite]
date_counts=df.creat_dt.value_counts().sort_index()
cum=date_counts.cumsum()
cut_train=(cum-90000).abs().idxmin()
cut_cal=(cum-120000).abs().idxmin()
ttr=np.flatnonzero((df.creat_dt<=cut_train).values)
tca=np.flatnonzero(((df.creat_dt>cut_train)&(df.creat_dt<=cut_cal)).values)
tte=np.flatnonzero((df.creat_dt>cut_cal).values)
assert len(ttr)+len(tca)+len(tte)==len(df)
assert df.creat_dt.iloc[ttr].max()<df.creat_dt.iloc[tca].min()<df.creat_dt.iloc[tte].min()
rn=len(ttr);rc=len(tca)
random_match=(order[:rn],order[rn:rn+rc],order[rn+rc:])
np.savez_compressed(R/'split_indices_v2.npz',train=itr,calibration=ica,test=ite,
    temporal_train=ttr,temporal_calibration=tca,temporal_test=tte,
    matched_random_train=random_match[0],matched_random_calibration=random_match[1],matched_random_test=random_match[2])
protocol={
    'version':'v2','seed':SEED,'subsample_seeds':SUBSEEDS,'target':'raw price','metric':'RMSE',
    'selection':'No new model selection; V1 LightGBM_raw_all remains selected.',
    'tree_params':PARAMS,'n_estimators':TREES,'quantile_trees':QUANTILE_TREES,
    'controlled_design':{
        'algorithm':'KNN k=5 vs LightGBM, same 20k rows and exactly same 19 columns',
        'training_size':'LightGBM at 20k vs 90k, with 19 columns and with complete features',
        'feature_pipeline':'LightGBM 19-column old pipeline vs complete new pipeline at each training size',
        'preprocessing':'Old numeric transform is fitted once on 90k training X and shared by both algorithms and all size arms; no targets used. New target encoders fit only on each arm training labels.',
        'limitation':'Frozen configuration comparison, not equal hyperparameter-search information budgets. V1 tree count came from 90k CV; KNN k was inherited from original project.',
        'interaction':'Sequential RMSE differences are order-dependent; 2x2 design reports interaction.'},
    'temporal':{'train_through':str(cut_train.date()),'calibration_through':str(cut_cal.date()),
        'sizes':[len(ttr),len(tca),len(tte)],'date_overlap':False,
        'control':'Random split of exactly same sizes; all model and interval settings held fixed',
        'limitation':'Retrospective robustness check on historically inspected data and frozen V1 settings, not a new prospective blind test.'},
    'intervals':'Keep frozen interval method and settings; no tuning against V2 subgroup coverage.',
    'ci':'Wilson 95% intervals for coverage; paired row bootstrap for same-car error differences; group bootstrap is conditional on fitted model.',
    'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
    'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','lightgbm']}}
dump(protocol,'protocol_before_run.json')
date_counts.rename('n').to_csv(R/'listing_date_counts.csv')
log(f'Protocol saved; temporal sizes: {len(ttr)}/{len(tca)}/{len(tte)}. Cuts {cut_train.date()} / {cut_cal.date()}.')

# Shared original 19 numerical columns: transform is identical for both methods.
des=Designer()
old_full=des.fit_transform(raw.iloc[itr])
old_test_full=des.transform(raw.iloc[ite])
xt19=des.columns(old_full,'knn_full')
xte19=des.columns(old_test_full,'knn_full')
features19=[des.feature_names_[j] for j in des.slices_['knn_full']]
assert len(features19)==19
dump({'old_19_features':features19},'feature_definitions.json')
del old_full,old_test_full
preds={}; rows=[]; sample_indices={}
for seed in SUBSEEDS:
    take=np.random.default_rng(seed).choice(90000,size=20000,replace=False)
    sample_indices[str(seed)]=itr[take]
    knn=KNeighborsRegressor(n_neighbors=5,algorithm='ball_tree',n_jobs=args.threads)
    knn.fit(xt19[take],train.price.values[take])
    name=f'KNN_20k_old19_s{seed}'
    preds[name]=knn.predict(xte19)
    rows.append(dict(model=name,algorithm='KNN',train_n=20000,features='old19',subsample_seed=seed,**metrics(test.price.values,preds[name])))
    log(f'{name}: RMSE {rows[-1]["RMSE"]:.1f}, MAE {rows[-1]["MAE"]:.1f}')
    m=fit_lgb(xt19[take],train.price.values[take])
    name=f'LGBM_20k_old19_s{seed}'
    preds[name]=pp(m.predict(xte19))
    rows.append(dict(model=name,algorithm='LightGBM',train_n=20000,features='old19',subsample_seed=seed,**metrics(test.price.values,preds[name])))
    m.booster_.save_model(str(M/f'{name}.txt'))
    log(f'{name}: RMSE {rows[-1]["RMSE"]:.1f}, MAE {rows[-1]["MAE"]:.1f}')
    fb,x,[xv]=feature_fit(train.iloc[take],[test])
    m=fit_lgb(x,train.price.values[take],cat=CAT)
    name=f'LGBM_20k_full_s{seed}'
    preds[name]=pp(m.predict(xv))
    rows.append(dict(model=name,algorithm='LightGBM',train_n=20000,features='full',subsample_seed=seed,**metrics(test.price.values,preds[name])))
    m.booster_.save_model(str(M/f'{name}.txt'))
    joblib.dump(fb,M/f'{name}_features.joblib')
    pd.DataFrame(rows).to_csv(R/'controlled_metrics.csv',index=False)
    log(f'{name}: RMSE {rows[-1]["RMSE"]:.1f}, MAE {rows[-1]["MAE"]:.1f}')
    del x,xv,m,fb,knn
np.savez_compressed(R/'subsample_indices.npz',**sample_indices)
m=fit_lgb(xt19,train.price.values)
name='LGBM_90k_old19'
preds[name]=pp(m.predict(xte19))
rows.append(dict(model=name,algorithm='LightGBM',train_n=90000,features='old19',subsample_seed=None,**metrics(test.price.values,preds[name])))
m.booster_.save_model(str(M/f'{name}.txt'))
joblib.dump(des,M/'old19_shared_transform.joblib')
log(f'{name}: RMSE {rows[-1]["RMSE"]:.1f}, MAE {rows[-1]["MAE"]:.1f}')
del xt19,xte19,des,m
fb,x,[xte,xca]=feature_fit(train,[test,cal])
m=fit_lgb(x,train.price.values,cat=CAT)
name='LGBM_90k_full'
preds[name]=pp(m.predict(xte));pca=pp(m.predict(xca))
rows.append(dict(model=name,algorithm='LightGBM',train_n=90000,features='full',subsample_seed=None,**metrics(test.price.values,preds[name])))
m.booster_.save_model(str(M/f'{name}.txt'));joblib.dump(fb,M/f'{name}_features.joblib')
pd.DataFrame(rows).to_csv(R/'controlled_metrics.csv',index=False)
pd.DataFrame({'SaleID':test.SaleID.values,'price':test.price.values,**preds}).to_csv(R/'controlled_predictions.csv',index=False)
v1=pd.read_csv(ROOT/'results'/'core'/'test_predictions.csv')
assert np.array_equal(v1.SaleID.values,test.SaleID.values)
v1diff=float(np.max(abs(v1.LightGBM_raw_all.values-preds[name])))
knndiff=float(np.max(abs(v1.Original_KNN_k5.values-preds[f'KNN_20k_old19_s{SEED}'])))
assert v1diff<1e-6 and knndiff<1e-6,(v1diff,knndiff)
dump({'max_abs_diff_main_point_prediction':v1diff,'max_abs_diff_original_knn':knndiff},'v1_reproduction_check.json')
log(f'V1 frozen main model reproduced, max prediction difference {v1diff:.3g}.')
del x,xte,xca,fb,m

# Paired, conditional bootstrap for the same benchmark records.
def paired_boot(y,a,b,reps=600,seed=SEED):
    ea=np.asarray(a)-y;eb=np.asarray(b)-y;rng=np.random.default_rng(seed)
    vals=np.empty((reps,2))
    for j in range(reps):
        ix=rng.integers(0,len(y),len(y))
        vals[j]=[np.sqrt(np.mean(ea[ix]**2))-np.sqrt(np.mean(eb[ix]**2)),np.mean(abs(ea[ix]))-np.mean(abs(eb[ix]))]
    out={'RMSE_diff':float(np.sqrt(np.mean(ea**2))-np.sqrt(np.mean(eb**2))),
         'MAE_diff':float(np.mean(abs(ea))-np.mean(abs(eb)))}
    for j,key in enumerate(['RMSE','MAE']):
        out[key+'_diff_CI95_low'],out[key+'_diff_CI95_high']=np.quantile(vals[:,j],[.025,.975])
    return out

comparisons=[]
for seed in SUBSEEDS:
    pairs=[('algorithm_20k_old19',f'LGBM_20k_old19_s{seed}',f'KNN_20k_old19_s{seed}'),
           ('training_size_old19','LGBM_90k_old19',f'LGBM_20k_old19_s{seed}'),
           ('features_at_20k',f'LGBM_20k_full_s{seed}',f'LGBM_20k_old19_s{seed}'),
           ('training_size_full','LGBM_90k_full',f'LGBM_20k_full_s{seed}')]
    for contrast,a,b in pairs:
        comparisons.append(dict(contrast=contrast,subsample_seed=seed,new=a,reference=b,
            **paired_boot(test.price.values,preds[a],preds[b],seed=seed)))
comparisons.append(dict(contrast='features_at_90k',subsample_seed=None,new='LGBM_90k_full',reference='LGBM_90k_old19',
    **paired_boot(test.price.values,preds['LGBM_90k_full'],preds['LGBM_90k_old19'])))
pd.DataFrame(comparisons).to_csv(R/'controlled_paired_differences.csv',index=False)
summary=pd.DataFrame(rows).groupby(['algorithm','train_n','features']).agg(
    runs=('model','size'),RMSE_mean=('RMSE','mean'),RMSE_seed_sd=('RMSE','std'),MAE_mean=('MAE','mean'),MAE_seed_sd=('MAE','std')).reset_index()
summary.to_csv(R/'controlled_summary.csv',index=False)
log('Controlled comparisons and paired intervals complete.')

# Temporal test and same-size random reference. Same point and quantile settings,
# proper/calibration/test partitions disjoint; no date shared across time blocks.
def cq(scores,alpha=.1):
    k=int(np.ceil((len(scores)+1)*(1-alpha)))
    return float(np.partition(scores,k-1)[k-1]) if k<=len(scores) else float('inf')
def wilson(successes,n,z=1.959963984540054):
    ph=successes/n;den=1+z*z/n
    centre=(ph+z*z/(2*n))/den
    half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return float(centre-half),float(centre+half)

temporal_rows=[];interval_rows=[];daily_rows=[];time_pred={}
for label,(a,b,c) in [('temporal',(ttr,tca,tte)),('matched_random',random_match)]:
    tr,ca,te=df.iloc[a],df.iloc[b],df.iloc[c]
    fb,x,[xc,xt]=feature_fit(tr,[ca,te])
    point=fit_lgb(x,tr.price.values,cat=CAT)
    pc,pt=pp(point.predict(xc)),pp(point.predict(xt))
    point.booster_.save_model(str(M/f'{label}_point.txt'))
    joblib.dump(fb,M/f'{label}_features.joblib')
    temporal_rows.append(dict(experiment=label,train_n=len(tr),calibration_n=len(ca),test_n=len(te),
        train_date_min=str(tr.creat_dt.min().date()),train_date_max=str(tr.creat_dt.max().date()),
        calibration_date_min=str(ca.creat_dt.min().date()),calibration_date_max=str(ca.creat_dt.max().date()),
        test_date_min=str(te.creat_dt.min().date()),test_date_max=str(te.creat_dt.max().date()),**metrics(te.price.values,pt)))
    log(f'{label} point: RMSE {temporal_rows[-1]["RMSE"]:.1f}, MAE {temporal_rows[-1]["MAE"]:.1f}.')
    quant={}
    for alpha,n in QUANTILE_TREES.items():
        q=fit_lgb(x,np.log1p(tr.price.values),n=n,cat=CAT,objective='quantile',alpha=alpha)
        quant[alpha]=(q.predict(xc),q.predict(xt))
        q.booster_.save_model(str(M/f'{label}_quantile_{alpha}.txt'))
        log(f'{label} quantile {alpha} complete.')
    lc,hc=np.minimum(quant[.05][0],quant[.95][0]),np.maximum(quant[.05][0],quant[.95][0])
    lt,ht=np.minimum(quant[.05][1],quant[.95][1]),np.maximum(quant[.05][1],quant[.95][1])
    qa=cq(abs(ca.price.values-pc))
    ql=cq(abs(np.log1p(ca.price.values)-np.log1p(pc)))
    qc=cq(np.maximum(lc-np.log1p(ca.price.values),np.log1p(ca.price.values)-hc))
    intervals={'absolute':(pp(pt-qa),pt+qa),'log':(expprice(np.log1p(pt)-ql),expprice(np.log1p(pt)+ql)),
        'uncalibrated_quantile':(expprice(lt),expprice(ht)),'CQR':(expprice(lt-qc),expprice(ht+qc))}
    out=pd.DataFrame({'SaleID':te.SaleID.values,'date':te.creat_dt.values,'price':te.price.values,'point':pt})
    for method,(lo,hi) in intervals.items():
        cover=(te.price.values>=lo)&(te.price.values<=hi)
        low,high=wilson(cover.sum(),len(cover))
        interval_rows.append(dict(experiment=label,method=method,n=len(cover),covered_n=int(cover.sum()),
            coverage=cover.mean(),CI95_low=low,CI95_high=high,median_width=np.median(hi-lo),mean_width=np.mean(hi-lo)))
        out[method+'_lower']=lo;out[method+'_upper']=hi
    out.to_csv(R/f'{label}_predictions.csv',index=False)
    time_pred[label]=out
    for date,part in out.groupby('date'):
        if len(part)<20:continue
        cov=(part.price>=part.CQR_lower)&(part.price<=part.CQR_upper)
        low,high=wilson(cov.sum(),len(part))
        daily_rows.append(dict(experiment=label,date=str(date.date()),coverage=cov.mean(),coverage_low=low,coverage_high=high,
                              **metrics(part.price.values,part.point.values)))
    dump({'absolute_q':qa,'log_q':ql,'CQR_q':qc,'train_indices_sha256':hashlib.sha256(a.tobytes()).hexdigest(),
        'calibration_indices_sha256':hashlib.sha256(b.tobytes()).hexdigest()},f'{label}_calibration.json')
    pd.DataFrame(temporal_rows).to_csv(R/'temporal_metrics.csv',index=False)
    pd.DataFrame(interval_rows).to_csv(R/'temporal_interval_metrics.csv',index=False)
    del fb,x,xc,xt,point,q
pd.DataFrame(daily_rows).to_csv(R/'temporal_daily_metrics.csv',index=False)

# V1 benchmark diagnostics use the unchanged main-model predictions and CQR
# intervals. Subgroup results are descriptive; they do not select or recalibrate.
v1ints=pd.read_csv(ROOT/'results'/'core'/'test_intervals.csv')
assert np.array_equal(v1ints.SaleID.values,test.SaleID.values)
te=test.copy()
te['age_band']=pd.cut(add_time_features(test).age_years,[-np.inf,3,6,9,12,15,np.inf]).astype(str)
te['price_quartile']=pd.cut(test.price,[-np.inf,*np.quantile(train.price,[.25,.5,.75]),np.inf],labels=['Q1','Q2','Q3','Q4']).astype(str)
te['power_band']=pd.cut(test.power,[-np.inf,60,100,160,600,np.inf]).astype(str).fillna('missing').replace('nan','missing')
te['predicted_price_quintile']=pd.qcut(preds['LGBM_90k_full'],5,labels=['Q1','Q2','Q3','Q4','Q5']).astype(str)
te['brand_group']=te.brand.astype(str).where(te.brand.isin(train.brand.value_counts().head(10).index),'other')
for col in ['bodyType','kilometer']:
    te[col]=te[col].astype(str).fillna('missing').replace('nan','missing')
group_columns=['price_quartile','age_band','bodyType','kilometer','power_band','brand_group']
model_map={'LightGBM_raw':preds['LGBM_90k_full'],'LightGBM_log':v1.LightGBM_log_all.values,
           'Original_KNN':preds[f'KNN_20k_old19_s{SEED}']}

def group_ci(y,p,seed,reps=400):
    e=np.asarray(p)-np.asarray(y);n=len(e)
    rng=np.random.default_rng(seed);res=[]
    for _ in range(reps):
        idx=rng.integers(0,n,n)
        res.append([np.mean(abs(e[idx])),np.sqrt(np.mean(e[idx]**2)),100*np.median(abs(e[idx])/y[idx])])
    out={}
    q=np.quantile(np.asarray(res),[.025,.975],axis=0)
    for j,name in enumerate(['MAE','RMSE','MedAPE_pct']):
        out[name+'_CI95_low']=q[0,j];out[name+'_CI95_high']=q[1,j]
    return out

group_rows=[];counter=0
for dim in group_columns:
    for level in sorted(te[dim].dropna().unique()):
        mask=(te[dim]==level).values
        y=te.price.values[mask]
        for name,pr in model_map.items():
            counter+=1
            group_rows.append(dict(dimension=dim,level=str(level),model=name,median_price=np.median(y),
                **metrics(y,pr[mask]),**group_ci(y,pr[mask],SEED+counter)))
pd.DataFrame(group_rows).to_csv(R/'group_errors_with_CI.csv',index=False)
cover=(v1ints.price.values>=v1ints.CQR_lower.values)&(v1ints.price.values<=v1ints.CQR_upper.values)
width=v1ints.CQR_upper.values-v1ints.CQR_lower.values
cover_rows=[]
for dim in ['overall','predicted_price_quintile','age_band','bodyType','power_band','brand_group']:
    levels=['all'] if dim=='overall' else sorted(te[dim].dropna().unique())
    for level in levels:
        mask=np.ones(len(te),dtype=bool) if dim=='overall' else (te[dim]==level).values
        n=int(mask.sum());k=int(cover[mask].sum());lo,hi=wilson(k,n)
        cover_rows.append(dict(dimension=dim,level=str(level),n=n,covered_n=k,coverage=k/n,
            CI95_low=lo,CI95_high=hi,median_width=np.median(width[mask]),mean_width=np.mean(width[mask]),
            below_nominal_by_pointwise_CI=hi<.9))
pd.DataFrame(cover_rows).to_csv(R/'CQR_group_coverage_with_CI.csv',index=False)

# Age-by-price cross-tab helps separate the price-scale effect from age-related
# differences. Descriptive stratification, not a causal adjustment.
cross=[]
for (age,price),part in te.groupby(['age_band','price_quartile'],observed=True):
    loc=te.index.get_indexer(part.index)
    cross.append(dict(age_band=age,price_quartile=price,**metrics(part.price.values,preds['LGBM_90k_full'][loc])))
pd.DataFrame(cross).to_csv(R/'age_by_price_error_crosstab.csv',index=False)

# Bootstrap at listing-date level: all records on a sampled date move together.
# With only a short temporal test horizon this measures limited date variability.
t=time_pred['temporal']
daily=t.assign(sq=(t.point-t.price)**2,ab=abs(t.point-t.price),cover=(t.price>=t.CQR_lower)&(t.price<=t.CQR_upper)).groupby('date').agg(
    n=('price','size'),sq=('sq','sum'),ab=('ab','sum'),covered=('cover','sum'))
rng=np.random.default_rng(SEED);bb=[]
for _ in range(2000):
    d=daily.iloc[rng.integers(0,len(daily),len(daily))].sum()
    bb.append([np.sqrt(d.sq/d.n),d.ab/d.n,d.covered/d.n])
dump({'n_test_dates':len(daily),'replicates':2000,'method':'listing-day cluster percentile bootstrap',
      'RMSE_CI95':np.quantile(np.asarray(bb)[:,0],[.025,.975]).tolist(),
      'MAE_CI95':np.quantile(np.asarray(bb)[:,1],[.025,.975]).tolist(),
      'CQR_coverage_CI95':np.quantile(np.asarray(bb)[:,2],[.025,.975]).tolist(),
      'limitation':'Only eight test dates; not evidence about seasonality or year-to-year generalization.'},'temporal_day_cluster_bootstrap.json')
dump({'status':'completed','elapsed_minutes':(time.time()-START)/60,'controlled_models':len(rows),
    'temporal_experiments':2,'group_error_rows':len(group_rows),'coverage_groups':len(cover_rows),
    'new_model_selection':False,'v1_point_predictions_reproduced':True},'completion.json')
log('V2 ANALYSES COMPLETED')
