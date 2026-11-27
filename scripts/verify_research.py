"""Independent checks of new split identities, saved predictions and statistics."""
from pathlib import Path
import os,sys,json
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from src.clean import clean,V_COLS
from src.features import add_time_features
X=ROOT/'results/extended';D=ROOT/'results/depth';checks={}
def check(name,value):
    checks[name]=bool(value)
    if not checks[name]:print('FAIL: '+name,flush=True)
def same(a,b):return np.allclose(a,b,rtol=1e-9,atol=1e-7,equal_nan=True)
raw=pd.read_csv(PROJECT/'data/raw/used_car_train_20200313.csv',sep=' ')
df=clean(raw,verbose=False).reset_index(drop=True);z=np.load(ROOT/'results/core/split_indices.npz')
tr=df.iloc[z['train']];te=df.iloc[z['test']]

sp=pd.read_csv(X/'X1_spline_age_curve.csv');al=pd.read_csv(X/'X1_ale_age_curve.csv');x1=json.loads((X/'X1_summary.json').read_text())
check('X1_curve_correlation',same(np.corrcoef(np.interp(al.age_years.iloc[1:],sp.age_years,sp.effect_log),al.ale_effect_log.iloc[1:])[0,1],x1['spline_vs_ale_correlation']))
check('X1_spline_CI_order',((sp.lo95<=sp.effect_log)&(sp.effect_log<=sp.hi95)).all())
br=pd.read_csv(X/'X1_brand_age_association.csv');big=br[br.n>=100]
check('X1_mixed_brand_slope_scale',same(br.annual_association_pct,100*np.expm1(br.age_slope)))
check('X1_brand_correlation',same(big.price_premium_pct.corr(big.annual_depr_pct,method='spearman'),x1['spearman_premium_vs_depr']))
diag=json.loads((X/'X1_mixed_diagnostics.json').read_text())
check('X1_mixed_converged_candidates',all(any(r.get('converged') and np.isfinite(r.get('llf',np.nan)) for r in diag if r['model']==m) for m in ['intercept','intercept_slope']))
ol=pd.read_csv(X/'X1_brand_OLS_HC3.csv');oz=np.load(X/'X1_brand_OLS_contrasts.npz')
beta=oz['contrasts']@oz['params'];se=np.sqrt(np.einsum('ij,jk,ik->i',oz['contrasts'],oz['cov'],oz['contrasts']))
check('X1_HC3_estimates',same(ol.slope,beta) and same(ol.se_HC3,se))
check('X1_HC3_intervals',same(ol.lo95,beta-1.96*se) and same(ol.hi95,beta+1.96*se))
cent=pd.read_csv(X/'X1_centering_sensitivity.csv')
check('X1_centering_sensitivity',all(same((big.u_intercept+big.u_age*(r.reference_age-x1['reference_age_years'])).corr(big.age_slope,method='spearman'),r.spearman_level_vs_slope) for r in cent.itertuples()))

lc=pd.read_csv(X/'X2_learning_repeats.csv');pred=pd.read_csv(X/'X2_validation_predictions.csv');idx=np.load(X/'X2_indices.npz')
check('X2_42_recipe_fits',len(lc)==42 and lc.groupby(['model','seed']).size().eq(7).all())
check('X2_validation_train_only',len(idx['validation'])==18000 and set(idx['validation'])<=set(z['train']) and not(set(idx['validation'])&set(idx['pool'])))
check('X2_prediction_identity',np.array_equal(pred.SaleID,df.iloc[idx['validation']].SaleID) and same(pred.price,df.iloc[idx['validation']].price))
check('X2_sample_isolation',all(len(idx[f's{int(r.seed)}_n{int(r.n_train)}'])==r.n_train and set(idx[f's{int(r.seed)}_n{int(r.n_train)}'])<=set(idx['pool']) for r in lc.itertuples()))
check('X2_all_errors_recomputed',all(same(np.sqrt(np.mean((pred[r.prediction_column]-pred.price)**2)),r.RMSE) and same(np.mean(abs(pred[r.prediction_column]-pred.price)),r.MAE) for r in lc.itertuples()))
summary=pd.read_csv(X/'X2_learning_repeat_summary.csv')
check('X2_SD_recomputed',all(same(lc[(lc.model==r.model)&(lc.n_train==r.n_train)].RMSE.std(ddof=1),r.RMSE_sd) for r in summary.itertuples()))
single=pd.read_csv(X/'X2_learning_curve.csv');check('X2_original_seed_preserved',same(single.RMSE,lc[lc.seed==20261026].RMSE))
fits=pd.read_csv(X/'X2_learning_fit_by_seed.csv')
check('X2_slope_summary',all(same(r.RMSE_drop_per_doubling_pct,100*(1-2**np.polyfit(np.log(g.n_train),np.log(g.RMSE),1)[0])) for r in fits.itertuples() for g in [lc[(lc.model==r.model)&(lc.seed==r.seed)]]))

iv=pd.read_csv(ROOT/'results/core/test_intervals.csv');flags=pd.read_csv(X/'X3_benchmark_flags.csv');xs=json.loads((X/'X3_summary.json').read_text())
status=np.where(iv.price<iv.CQR_lower,'below',np.where(iv.price>iv.CQR_upper,'above','inside'))
check('X3_ids_and_flags',np.array_equal(iv.SaleID,flags.SaleID) and np.array_equal(flags.flag,status))
check('X3_rates',all(same(100*np.mean(status==s),xs[s+'_pct']) for s in ['below','above','inside']))
check('X3_point_relative_gaps',same(xs['median_gap_below_pct'],100*np.median(1-iv.price[status=='below']/iv.point[status=='below'])) and same(xs['median_gap_above_pct'],100*np.median(iv.price[status=='above']/iv.point[status=='above']-1)))
check('X3_compatibility_alias',(X/'X3_discrepancy_by_segment.csv').read_bytes()==(X/'X3_mispricing_by_segment.csv').read_bytes())
known=pd.DataFrame({'age':add_time_features(tr).age_years.values,'km':tr.kilometer.values,'power':tr.power.values,
    'brand median training price':tr.groupby('brand').price.transform('median').values,'price':np.log1p(tr.price.values)})
c=pd.concat([tr[V_COLS].reset_index(drop=True),known],axis=1).corr(method='spearman').loc[V_COLS,known.columns]
saved=pd.read_csv(X/'X4_vfeature_correlations.csv').set_index('v_feature')
check('X4_correlations',same(c,saved))
sv=np.linalg.svd((tr[V_COLS]-tr[V_COLS].mean())/tr[V_COLS].std(ddof=0),compute_uv=False)
x4=json.loads((X/'X4_summary.json').read_text());check('X4_rank',int((sv>sv[0]*1e-6).sum())==x4['rank_rel_tol_1e-6'])

ap=pd.read_csv(D/'D1_ablation_predictions.csv');am=pd.read_csv(D/'D1_ablation_metrics.csv');pdiff=pd.read_csv(D/'D1_paired_differences.csv');draw=np.load(D/'D1_bootstrap_draws.npz')
check('D1_same_benchmark',np.array_equal(ap.SaleID,iv.SaleID) and same(ap.price,iv.price) and same(ap.full,iv.point))
check('D1_metrics',all(same(np.sqrt(np.mean((ap[r.arm]-ap.price)**2)),r.RMSE) and same(np.mean(abs(ap[r.arm]-ap.price)),r.MAE) for r in am.itertuples()))
check('D1_paired_CI',all(same([r.RMSE_CI95_low,r.RMSE_CI95_high],np.quantile(draw[r.arm][:,0],[.025,.975])) and same([r.MAE_CI95_low,r.MAE_CI95_high],np.quantile(draw[r.arm][:,1],[.025,.975])) for r in pdiff.itertuples()))
for arm in ['no_TE','no_v','no_TE_no_v']:
    fb=joblib.load(ROOT/f'models/depth/D1_{arm}_features.joblib');m=lgb.Booster(model_file=str(ROOT/f'models/depth/D1_{arm}.txt'))
    pp=np.maximum(m.predict(fb.transform(te.iloc[:1000]),num_threads=4),0)
    check('D1_saved_model_'+arm,same(pp,ap[arm].iloc[:1000]))

dz=np.load(D/'D2_development_indices.npz');flat=np.concatenate([dz[k] for k in dz.files])
check('D2_development_partition',len(np.unique(flat))==90000 and set(flat)==set(z['train']) and [len(dz[k]) for k in ['train','calibration','validation']]==[54000,18000,18000])
par=json.loads((D/'D2_calibration_parameters.json').read_text());dm=pd.read_csv(D/'D2_interval_metrics.csv');dg=pd.read_csv(D/'D2_group_metrics.csv')
for scene in ['development','benchmark']:
    ca=pd.read_csv(D/f'D2_{scene}_calibration.csv');ev=pd.read_csv(D/f'D2_{scene}_intervals.csv');pts=pd.read_csv(D/f'D2_{scene}_training_points.csv');pa=par[scene]
    check('D2_'+scene+'_disjoint',not(set(ca.SaleID)&set(ev.SaleID)) and not(set(pts.SaleID)&(set(ca.SaleID)|set(ev.SaleID))))
    edges=np.quantile(pts.point,[.2,.4,.6,.8]);check('D2_'+scene+'_training_boundaries',same(edges,pa['edges']))
    cg=np.searchsorted(edges,ca.point,side='right')+1;eg=np.searchsorted(edges,ev.point,side='right')+1
    check('D2_'+scene+'_groups',np.array_equal(cg,ca.group) and np.array_equal(eg,ev.group))
    score=np.maximum(ca.qlo_log-np.log1p(ca.price),np.log1p(ca.price)-ca.qhi_log)
    check('D2_'+scene+'_calibration_scores',same(score,ca.score))
    q=np.sort(score)[int(np.ceil((len(score)+1)*.9))-1];check('D2_'+scene+'_global_quantile',same(q,pa['global_q']))
    for g in range(1,6):
        ss=np.sort(score[cg==g]);k=int(np.ceil((len(ss)+1)*.9));gg=ss[k-1] if len(ss)>=200 else q
        check(f'D2_{scene}_group{g}_quantile',same(gg,pa['group_q'][str(g)]))
    for method in ['global','group']:
        qs=q if method=='global' else np.array([pa['group_q'][str(g)] for g in eg])
        lo=np.expm1(np.clip(ev.qlo_log-qs,0,14));hi=np.expm1(np.clip(ev.qhi_log+qs,0,14))
        check(f'D2_{scene}_{method}_intervals',same(lo,ev[method+'_lo']) and same(hi,ev[method+'_hi']) and (lo<=hi).all())
        covered=(ev.price>=lo)&(ev.price<=hi);w=hi-lo;score=w+20*np.maximum(lo-ev.price,0)+20*np.maximum(ev.price-hi,0)
        r=dm[(dm.scenario==scene)&(dm.method==method)].iloc[0]
        check(f'D2_{scene}_{method}_metrics',same([covered.mean(),w.mean(),np.median(w),score.mean()],[r.coverage,r.mean_width,r.median_width,r.mean_interval_score_90]))
        check(f'D2_{scene}_{method}_subgroups',all(same(covered[eg==g].mean(),dg[(dg.scenario==scene)&(dg.method==method)&(dg.group==g)].coverage.item()) for g in range(1,6)))
    if scene=='benchmark':check('D2_global_matches_formal_core',same(ev.global_lo,iv.CQR_lower) and same(ev.global_hi,iv.CQR_upper))
(ROOT/'results/research_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2));assert all(checks.values()),[k for k,v in checks.items() if not v]
print(f'{len(checks)} research checks passed.',flush=True)
