"""D1 factorial feature ablation and D2 fixed-group CQR diagnostics.

The three research questions and formal point/interval models remain unchanged.
All scenarios were specified in docs/depth_protocol.md before this run.
"""
from pathlib import Path
import argparse,os,sys,json,time,hashlib
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=4);a=ap.parse_args()
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]=str(a.threads)
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from src.clean import clean
from src.features import FeatureBuilder
R=ROOT/'results/depth';M=ROOT/'models/depth'
for p in [R,M]:p.mkdir(parents=True,exist_ok=True)
SEED=20261026;START=time.time();ALL=('G1','G2','G3','G4','G5')
CAT=['bodyType','fuelType','gearbox','notRepairedDamage','brand','model']
PARAMS=dict(learning_rate=.05,num_leaves=63,min_child_samples=30,colsample_bytree=.8,subsample=.85,
    subsample_freq=1,reg_lambda=1.,random_state=SEED,n_jobs=a.threads,verbosity=-1,deterministic=True,force_col_wise=True)
def log(s):print(f'[{(time.time()-START)/60:.1f} min] {s}',flush=True)
def dump(obj,name):(R/name).write_text(json.dumps(obj,indent=2,default=float),encoding='utf-8')
def metrics(y,p):
    e=p-y;return {'RMSE':float(np.sqrt(np.mean(e**2))),'MAE':float(np.mean(abs(e)))}
def cq(s):
    k=int(np.ceil((len(s)+1)*.9))
    return float(np.partition(s,k-1)[k-1]) if k<=len(s) else float('inf')
def inverse(x):return np.maximum(np.expm1(np.clip(x,0,14)),0)
def wilson(k,n):
    z=1.959963984540054;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
def interval_metrics(y,lo,hi):
    covered=(y>=lo)&(y<=hi);w=hi-lo;score=w+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)
    l,h=wilson(covered.sum(),len(y))
    return {'n':len(y),'coverage':float(covered.mean()),'CI95_low':float(l),'CI95_high':float(h),
        'mean_width':float(w.mean()),'median_width':float(np.median(w)),
        'mean_interval_score_90':float(score.mean())}

raw=pd.read_csv(PROJECT/'data/raw/used_car_train_20200313.csv',sep=' ')
df=clean(raw,verbose=False).reset_index(drop=True)
split=np.load(ROOT/'results/core/split_indices.npz')
train,cal,test=[df.iloc[split[k]] for k in ['train','calibration','test']]
protocol=PROJECT/'docs/depth_protocol.md'
dump({'seed':SEED,'tree_count':1086,'quantile_tree_counts':[1379,1094],
      'params':PARAMS,'nominal_coverage':.9,'bins':5,'minimum_calibration_per_bin':200,
      'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
      'benchmark_scope':'Historically reused internal benchmark; no model selection or bin tuning.'},'protocol.json')

# D1: factorial removal on identical data and frozen raw-price configuration.
core=pd.read_csv(ROOT/'results/core/test_predictions.csv')
assert np.array_equal(core.SaleID,test.SaleID)
predictions={'SaleID':test.SaleID.values,'price':test.price.values,'full':core.LightGBM_raw_all.values}
rows=[{'arm':'full','has_TE':True,'has_v':True,'train_n':len(train),'trees':1086,**metrics(test.price.values,predictions['full'])}]
for name,omit in [('no_TE',{'G3'}),('no_v',{'G5'}),('no_TE_no_v',{'G3','G5'})]:
    groups=tuple(g for g in ALL if g not in omit);fb=FeatureBuilder(groups,seed=SEED);x=fb.fit_transform(train)
    model=lgb.LGBMRegressor(n_estimators=1086,**PARAMS).fit(x,train.price.values,categorical_feature=CAT)
    predictions[name]=np.maximum(model.predict(fb.transform(test)),0)
    rows.append({'arm':name,'has_TE':'G3' in groups,'has_v':'G5' in groups,'train_n':len(train),'trees':1086,**metrics(test.price.values,predictions[name])})
    model.booster_.save_model(str(M/f'D1_{name}.txt'));joblib.dump(fb,M/f'D1_{name}_features.joblib')
    log(f'D1 {name}: RMSE {rows[-1]["RMSE"]:.1f}')
tab=pd.DataFrame(rows);tab.to_csv(R/'D1_ablation_metrics.csv',index=False)
pd.DataFrame(predictions).to_csv(R/'D1_ablation_predictions.csv',index=False)
y=test.price.values;e0=predictions['full']-y;paired=[];draws={}
for name in ['no_TE','no_v','no_TE_no_v']:
    e=predictions[name]-y;rng=np.random.default_rng(SEED);b=[]
    for _ in range(600):
        ix=rng.integers(0,len(y),len(y))
        b.append([np.sqrt(np.mean(e[ix]**2))-np.sqrt(np.mean(e0[ix]**2)),np.mean(abs(e[ix]))-np.mean(abs(e0[ix]))])
    b=np.asarray(b);draws[name]=b
    paired.append({'arm':name,'RMSE_difference':np.sqrt(np.mean(e**2))-np.sqrt(np.mean(e0**2)),
        'RMSE_CI95_low':np.quantile(b[:,0],.025),'RMSE_CI95_high':np.quantile(b[:,0],.975),
        'MAE_difference':np.mean(abs(e))-np.mean(abs(e0)),
        'MAE_CI95_low':np.quantile(b[:,1],.025),'MAE_CI95_high':np.quantile(b[:,1],.975)})
pd.DataFrame(paired).to_csv(R/'D1_paired_differences.csv',index=False)
np.savez_compressed(R/'D1_bootstrap_draws.npz',**draws)
v=tab.set_index('arm').RMSE
dump({'RMSE_difference_of_differences':float(v.no_TE_no_v-v.no_v-v.no_TE+v.full),
    'definition':'RMSE(no_TE_no_v) - RMSE(no_v) - RMSE(no_TE) + RMSE(full)',
    'interpretation':'Non-additivity on the RMSE scale, not causal interaction; conditional bootstrap, 600 replicates.'},'D1_summary.json')

# D2: train-only development split plus unchanged formal core models.
pool,valpos=train_test_split(np.arange(len(train)),test_size=18000,random_state=SEED)
fitpos,calpos=train_test_split(pool,test_size=18000,random_state=SEED+100)
np.savez_compressed(R/'D2_development_indices.npz',train=split['train'][fitpos],calibration=split['train'][calpos],validation=split['train'][valpos])
tables=[];all_groups=[];calibrations={}
for scenario,tr,ca,te in [('development',train.iloc[fitpos],train.iloc[calpos],train.iloc[valpos]),('benchmark',train,cal,test)]:
    if scenario=='development':
        fb=FeatureBuilder(ALL,seed=SEED);xt=fb.fit_transform(tr);xc=fb.transform(ca);xe=fb.transform(te)
        point=lgb.LGBMRegressor(n_estimators=1086,**PARAMS).fit(xt,tr.price.values,categorical_feature=CAT)
        point.booster_.save_model(str(M/'D2_development_point.txt'));joblib.dump(fb,M/'D2_development_features.joblib')
        # Row-wise transform is the prediction function used for new observations;
        # boundaries depend only on fitted model/training X, never calibration y.
        ptr=np.maximum(point.predict(fb.transform(tr)),0);pc=np.maximum(point.predict(xc),0);pt=np.maximum(point.predict(xe),0)
        qpred=[]
        for alpha,trees in [(.05,1379),(.95,1094)]:
            q=lgb.LGBMRegressor(n_estimators=trees,objective='quantile',alpha=alpha,**PARAMS).fit(xt,np.log1p(tr.price.values),categorical_feature=CAT)
            q.booster_.save_model(str(M/f'D2_development_q{alpha}.txt'))
            qpred.append([q.predict(xc),q.predict(xe)])
    else:
        md=ROOT/'models/core';fb=joblib.load(md/'LightGBM_raw_all_features.joblib');point=lgb.Booster(model_file=str(md/'LightGBM_raw_all.txt'))
        ptr=np.maximum(point.predict(fb.transform(tr),num_threads=a.threads),0)
        pc=np.maximum(point.predict(fb.transform(ca),num_threads=a.threads),0);pt=np.maximum(point.predict(fb.transform(te),num_threads=a.threads),0)
        qfb=joblib.load(md/'quantile_features.joblib');xc=qfb.transform(ca);xe=qfb.transform(te);qpred=[]
        for alpha in [.05,.95]:
            q=lgb.Booster(model_file=str(md/f'quantile_{alpha}.txt'))
            qpred.append([q.predict(xc,num_threads=a.threads),q.predict(xe,num_threads=a.threads)])
    loc=np.minimum(qpred[0][0],qpred[1][0]);hic=np.maximum(qpred[0][0],qpred[1][0])
    lot=np.minimum(qpred[0][1],qpred[1][1]);hit=np.maximum(qpred[0][1],qpred[1][1])
    edges=np.quantile(ptr,[.2,.4,.6,.8]);assert np.all(np.diff(edges)>0)
    gc=np.searchsorted(edges,pc,side='right')+1;gt=np.searchsorted(edges,pt,side='right')+1
    scores=np.maximum(loc-np.log1p(ca.price.values),np.log1p(ca.price.values)-hic);global_q=cq(scores)
    group_q={};group_n={}
    for g in range(1,6):
        mask=gc==g;group_n[g]=int(mask.sum());group_q[g]=cq(scores[mask]) if mask.sum()>=200 else global_q
    result=pd.DataFrame({'SaleID':te.SaleID.values,'price':te.price.values,'point':pt,'group':gt,'qlo_log':lot,'qhi_log':hit})
    calibrations[scenario]={'edges':edges.tolist(),'global_q':global_q,'group_q':group_q,'group_n':group_n,
        'n_train':len(tr),'n_calibration':len(ca),'n_evaluation':len(te)}
    pd.DataFrame({'SaleID':tr.SaleID.values,'point':ptr}).to_csv(R/f'D2_{scenario}_training_points.csv',index=False)
    pd.DataFrame({'SaleID':ca.SaleID.values,'price':ca.price.values,'point':pc,'group':gc,'qlo_log':loc,'qhi_log':hic,'score':scores}).to_csv(R/f'D2_{scenario}_calibration.csv',index=False)
    for method,qs in [('global',global_q),('group',np.array([group_q[g] for g in gt]))]:
        lo=inverse(lot-qs);hi=inverse(hit+qs)
        assert np.all(lo<=hi), 'Crossing calibrated intervals must be investigated'
        result[method+'_lo']=lo;result[method+'_hi']=hi
        tables.append({'scenario':scenario,'method':method,**interval_metrics(te.price.values,lo,hi)})
        for g in range(1,6):
            mask=gt==g
            all_groups.append({'scenario':scenario,'method':method,'group':g,**interval_metrics(te.price.values[mask],lo[mask],hi[mask])})
    result.to_csv(R/f'D2_{scenario}_intervals.csv',index=False)
    log(f'D2 {scenario}: global {tables[-2]["coverage"]:.4f}, grouped {tables[-1]["coverage"]:.4f}')
pd.DataFrame(tables).to_csv(R/'D2_interval_metrics.csv',index=False)
pd.DataFrame(all_groups).to_csv(R/'D2_group_metrics.csv',index=False)
dump(calibrations,'D2_calibration_parameters.json')
dump({'status':'completed','elapsed_minutes':(time.time()-START)/60,
    'formal_model_unchanged':True,'D1_new_fits':3,'D2_new_fits':3},'completion.json')
log('Research depth completed')
