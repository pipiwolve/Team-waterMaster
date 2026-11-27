"""Independent arithmetic and split checks for the V2 saved results."""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
R=ROOT/'results'/'robustness'
checks={}
p=pd.read_csv(R/'controlled_predictions.csv')
m=pd.read_csv(R/'controlled_metrics.csv').set_index('model')
checks['controlled_rows_and_unique_ids']=len(p)==30000 and p.SaleID.is_unique
checks['eleven_controlled_fits']=len(m)==11
checks['controlled_metrics_recomputed']=all(
    np.isclose(np.sqrt(np.mean((p[n]-p.price)**2)),m.loc[n,'RMSE'])
    and np.isclose(np.mean(abs(p[n]-p.price)),m.loc[n,'MAE']) for n in m.index)
v1=pd.read_csv(ROOT/'results'/'core'/'test_predictions.csv')
checks['v1_selected_predictions_unchanged']=np.allclose(p.LGBM_90k_full,v1.LightGBM_raw_all,rtol=0,atol=1e-6)
checks['original_knn_predictions_unchanged']=np.allclose(p.KNN_20k_old19_s20261026,v1.Original_KNN_k5,rtol=0,atol=1e-6)
z=np.load(R/'split_indices_v2.npz')
checks['temporal_and_control_equal_sizes']=all(len(z['temporal_'+k])==len(z['matched_random_'+k]) for k in ['train','calibration','test'])
checks['all_splits_disjoint_complete']=all(len(np.unique(np.concatenate([z[pre+k] for k in ['train','calibration','test']])))==150000
    for pre in ['','temporal_','matched_random_'])
tm=pd.read_csv(R/'temporal_metrics.csv').set_index('experiment')
im=pd.read_csv(R/'temporal_interval_metrics.csv')
time_ok=True;int_ok=True
for label in ['temporal','matched_random']:
    d=pd.read_csv(R/f'{label}_predictions.csv')
    time_ok &= len(d)==tm.loc[label,'test_n'] and np.isclose(np.sqrt(np.mean((d.point-d.price)**2)),tm.loc[label,'RMSE'])
    for _,row in im[im.experiment==label].iterrows():
        lo,hi=d[row.method+'_lower'],d[row.method+'_upper']
        int_ok &= bool((lo<=hi).all()) and np.isclose(((d.price>=lo)&(d.price<=hi)).mean(),row.coverage)
checks['temporal_metrics_recomputed']=time_ok
checks['temporal_intervals_recomputed']=int_ok
t=tm.loc['temporal']
checks['temporal_dates_do_not_overlap']=t.train_date_max<t.calibration_date_min and t.calibration_date_max<t.test_date_min
cv=pd.read_csv(R/'CQR_group_coverage_with_CI.csv')
checks['coverage_counts_agree']=np.allclose(cv.covered_n/cv.n,cv.coverage)
checks['coverage_within_wilson_limits']=bool(((cv.CI95_low<=cv.coverage)&(cv.coverage<=cv.CI95_high)).all())
original=pd.read_csv(ROOT/'results'/'core'/'test_intervals.csv')
coverage=((original.price>=original.CQR_lower)&(original.price<=original.CQR_upper)).mean()
checks['v1_interval_coverage_unchanged']=np.isclose(coverage,cv.loc[cv.dimension=='overall','coverage'].iloc[0])
g=pd.read_csv(R/'group_errors_with_CI.csv')
checks['group_partition_counts']=bool(g.groupby(['dimension','model']).n.sum().eq(30000).all())
checks['group_CI_ordering']=all(bool((g[f'{n}_CI95_low']<=g[f'{n}_CI95_high']).all()) for n in ['MAE','RMSE','MedAPE_pct'])
checks={k:bool(v) for k,v in checks.items()}
(R/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2))
assert all(checks.values()),checks
