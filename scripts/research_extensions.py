"""Uncertainty and repeatability additions to the retained X1/X2 analyses."""
import json
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from src.clean import V_COLS
from src.features import FeatureBuilder,add_time_features
SEED=20261026
CAT=['bodyType','fuelType','gearbox','notRepairedDamage','brand','model']
def dump(obj,path):path.write_text(json.dumps(obj,indent=2,default=float),encoding='utf-8')
def metric(y,p):
    e=np.asarray(p)-np.asarray(y)
    return {'RMSE':float(np.sqrt(np.mean(e**2))),'MAE':float(np.mean(abs(e))),
            'MedAPE_pct':float(100*np.median(abs(e)/np.maximum(y,1)))}

def age_sensitivity(A,S,brand,cars,cage,edges,grid,eff,controls,fb,model,out,threads):
    # Alternative input intervention preserves observed month-unknown status.
    local=[];counts=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        b=cars[(cage>lo)&(cage<=hi)];counts.append(len(b))
        if not len(b):local.append(0.);continue
        predictions=[]
        for age in [lo,hi]:
            c=b.copy();c['reg_dt']=c.creat_dt-pd.to_timedelta(age*365.25,unit='D')
            predictions.append(model.predict(fb.transform(c),num_threads=threads))
        local.append(float(np.mean(predictions[1]-predictions[0])))
    effect=np.r_[0.,np.cumsum(local)];effect-=np.interp(1.,edges,effect)
    pd.DataFrame({'age_years':edges,'effect_log_preserve_missing':effect}).to_csv(out/'X1_age_sensitivity.csv',index=False)
    pd.DataFrame({'lo':edges[:-1],'hi':edges[1:],'n':counts,'local_log_change':local}).to_csv(out/'X1_age_bin_support.csv',index=False)
    # Fixed-effect interaction is an alternative estimator with HC3 uncertainty,
    # not an unconditional confidence interval for the shrunken mixed effects.
    yy,xx=patsy.dmatrices('log_price ~ age*C(brand) + '+controls,A,return_type='dataframe')
    fit=sm.OLS(yy,xx).fit(cov_type='HC3')
    ref=A.iloc[[0]].copy();contrasts=[];rows=[]
    for b,g in A.groupby('brand'):
        lo=ref.copy();lo['brand']=b;lo['age']=5.
        hi=lo.copy();hi['age']=6.
        d=np.asarray(patsy.build_design_matrices([xx.design_info],hi)[0]-patsy.build_design_matrices([xx.design_info],lo)[0])[0]
        beta=float(d@fit.params);se=float(np.sqrt(d@fit.cov_params()@d))
        contrasts.append(d);rows.append({'brand':b,'n_train':len(g),'age_p05':g.age.quantile(.05),
            'age_p95':g.age.quantile(.95),'slope':beta,'se_HC3':se,'lo95':beta-1.96*se,'hi95':beta+1.96*se,
            'annual_association_pct':100*np.expm1(beta),
            'annual_lo95_pct':100*np.expm1(beta-1.96*se),'annual_hi95_pct':100*np.expm1(beta+1.96*se)})
    estimates=pd.DataFrame(rows);estimates.to_csv(out/'X1_brand_OLS_HC3.csv',index=False)
    np.savez_compressed(out/'X1_brand_OLS_contrasts.npz',params=np.asarray(fit.params),cov=np.asarray(fit.cov_params()),contrasts=np.array(contrasts),brands=estimates.brand.astype(str).values)
    center=S.age.mean();b=brand[brand.n>=100].copy();center_rows=[]
    for age in [1,5,10,15,center]:
        level=b.u_intercept+b.u_age*(age-center)
        center_rows.append({'reference_age':age,'n_brands':len(b),
            'spearman_level_vs_slope':pd.Series(level).corr(b.age_slope,method='spearman')})
    pd.DataFrame(center_rows).to_csv(out/'X1_centering_sensitivity.csv',index=False)
    b24=estimates[estimates.brand.astype(str)=='24'].to_dict('records')
    dump({'brand_24_OLS_HC3':b24,'OLS_n':len(A),'mixed_n':len(S),
          'curve_ratio_price_plus1_at_10_preserve_missing_pct':float(100*np.exp(np.interp(10,edges,effect))),
          'nonempty_age_bins':int(np.sum(np.array(counts)>0)),
          'uncertainty':'OLS HC3 intervals are pointwise under the fixed-effect linear specification, not CIs for the mixed effects and not causal effects.',
          'sensitivity':'Both date interventions rebuild joint derived features including age-conditioned target encodings; neither is an independent causal age effect.'},out/'X1_added_summary.json')
    print('X1 uncertainty and sensitivity completed',flush=True)

def linear_frame(d):
    t=add_time_features(d)
    o=pd.DataFrame({'age_years':t.age_years,'kilometer':d.kilometer,'log_power':np.log1p(d.power),
        'power_missing':d.power.isna().astype(int),'damage_code_1':(d.notRepairedDamage==1).astype(int),
        'damage_missing':d.notRepairedDamage.isna().astype(int)},index=d.index)
    for c in ['gearbox','bodyType','fuelType','brand']:o[c]=d[c].fillna(-1).astype(str)
    return pd.concat([o,d[V_COLS]],axis=1)

def learning_curves(train,global_train_indices,out,threads):
    pool_pos,val_pos=train_test_split(np.arange(len(train)),test_size=18000,random_state=SEED)
    pool,val=train.iloc[pool_pos],train.iloc[val_pos]
    samples={'validation':global_train_indices[val_pos],'pool':global_train_indices[pool_pos]}
    predictions={'SaleID':val.SaleID.values,'price':val.price.values};rows=[];fits=[]
    nums=['age_years','kilometer','log_power','power_missing','damage_code_1','damage_missing']+V_COLS
    for seed in [SEED,SEED+1,SEED+2]:
        for n in [1000,2000,5000,10000,20000,40000,len(pool)]:
            sub=pool.sample(n,random_state=seed) if n<len(pool) else pool
            samples[f's{seed}_n{n}']=sub.index.to_numpy()
            ia,ib=train_test_split(np.arange(n),test_size=.1,random_state=seed)
            config=dict(learning_rate=.05,num_leaves=63,min_child_samples=30,colsample_bytree=.8,
                subsample=.85,subsample_freq=1,reg_lambda=1.,random_state=seed,n_jobs=threads,
                verbosity=-1,deterministic=True,force_col_wise=True)
            fbi=FeatureBuilder(seed=seed);xi=fbi.fit_transform(sub.iloc[ia]);xe=fbi.transform(sub.iloc[ib])
            es=lgb.LGBMRegressor(n_estimators=1400,**config).fit(xi,sub.price.values[ia],
                eval_set=[(xe,sub.price.values[ib])],categorical_feature=CAT,callbacks=[lgb.early_stopping(100,verbose=False)])
            trees=int(es.best_iteration_ or 1400);fb=FeatureBuilder(seed=seed);x=fb.fit_transform(sub)
            m=lgb.LGBMRegressor(n_estimators=trees,**config).fit(x,sub.price.values,categorical_feature=CAT)
            p=np.maximum(m.predict(fb.transform(val)),0)
            tr=[('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums),
                ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['gearbox','bodyType','fuelType','brand'])]
            ridge=make_pipeline(ColumnTransformer(tr),Ridge(alpha=1.)).fit(linear_frame(sub),np.log1p(sub.price.values))
            pr=np.maximum(np.expm1(np.clip(ridge.predict(linear_frame(val)),0,14)),0)
            for name,short,pp,nt in [('LightGBM (raw price, full features)','lgb',p,trees),('Ridge_log_v','ridge',pr,None)]:
                key=f'{short}_s{seed}_n{n}';predictions[key]=pp
                rows.append({'model':name,'seed':seed,'n_train':n,'trees':nt,'prediction_column':key,**metric(val.price.values,pp)})
            print(f'X2 seed {seed}, n={n}: RMSE {rows[-2]["RMSE"]:.1f} / {rows[-1]["RMSE"]:.1f}',flush=True)
            pd.DataFrame(rows).to_csv(out/'X2_learning_repeats.csv',index=False)
    lc=pd.DataFrame(rows);single=lc[lc.seed==SEED].copy()
    single.drop(columns=['seed','prediction_column']).to_csv(out/'X2_learning_curve.csv',index=False)
    summary=lc.groupby(['model','n_train']).agg(RMSE_mean=('RMSE','mean'),RMSE_sd=('RMSE','std'),RMSE_min=('RMSE','min'),RMSE_max=('RMSE','max'),MAE_mean=('MAE','mean'),MAE_sd=('MAE','std'),n_seeds=('seed','size')).reset_index()
    summary.to_csv(out/'X2_learning_repeat_summary.csv',index=False)
    transitions=[];singlefit={}
    for (name,seed),g in lc.groupby(['model','seed']):
        g=g.sort_values('n_train');br=np.polyfit(np.log(g.n_train),np.log(g.RMSE),1)[0];bm=np.polyfit(np.log(g.n_train),np.log(g.MAE),1)[0]
        result={'RMSE_drop_per_doubling_pct':100*(1-2**br),'MAE_drop_per_doubling_pct':100*(1-2**bm)}
        fits.append({'model':name,'seed':int(seed),**result})
        if seed==SEED:singlefit[name]=result
        for i in range(1,len(g)):
            before,after=g.iloc[i-1],g.iloc[i]
            transitions.append({'model':name,'seed':seed,'from_n':int(before.n_train),'to_n':int(after.n_train),'actual_RMSE_reduction_pct':100*(1-after.RMSE/before.RMSE)})
    l=single[single.model.str.startswith('LightGBM')];r=single[(single.model=='Ridge_log_v')&(single.n_train==72000)].RMSE.item()
    wins=l[l.RMSE<r];singlefit['lightgbm_smallest_n_beating_ridge_at_72k']=int(wins.n_train.min()) if len(wins) else None
    singlefit['validation']='Fixed 18k held-out training rows; 72k training pool; benchmark not used. Log-log slope summary, not every doubling or a forecast.'
    dump(singlefit,out/'X2_learning_curve_fit.json')
    pd.DataFrame(fits).to_csv(out/'X2_learning_fit_by_seed.csv',index=False)
    pd.DataFrame(transitions).to_csv(out/'X2_actual_size_changes.csv',index=False)
    pd.DataFrame(predictions).to_csv(out/'X2_validation_predictions.csv',index=False)
    np.savez_compressed(out/'X2_indices.npz',**samples)
