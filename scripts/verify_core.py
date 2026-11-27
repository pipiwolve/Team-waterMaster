"""Recompute key metrics from saved per-car predictions (no retraining)."""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
R=ROOT/'results'/'core'
p=pd.read_csv(R/'test_predictions.csv')
m=pd.read_csv(R/'test_metrics.csv').set_index('model')
checks={}
checks['rows_and_ids']=len(p)==30000 and p.SaleID.is_unique
checks['all_metrics_match']=all(
    np.isclose(np.sqrt(np.mean((p[n]-p.price)**2)),m.loc[n,'RMSE'])
    and np.isclose(np.mean(abs(p[n]-p.price)),m.loc[n,'MAE']) for n in m.index)
checks['old_knn_matches_archive']=np.isclose(m.loc['Original_KNN_k5','RMSE'],2255.22620568019,atol=1e-6)
ints=pd.read_csv(R/'test_intervals.csv')
iv=pd.read_csv(R/'prediction_intervals.csv').set_index('method')
checks['CQR_coverage_matches']=np.isclose(
    ((ints.price>=ints.CQR_lower)&(ints.price<=ints.CQR_upper)).mean(),iv.loc['CQR','coverage'])
checks['ordered_intervals']=bool((ints.CQR_lower<=ints.CQR_upper).all())
cv=pd.read_csv(R/'cv_by_fold.csv')
checks['complete_five_folds']=len(cv)==40 and cv.groupby('model').size().eq(5).all()
z=np.load(R/'split_indices.npz')
checks['split_disjoint_complete']=len(np.unique(np.concatenate([z['train'],z['calibration'],z['test']])))==150000
checks={k:bool(v) for k,v in checks.items()}
(R/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2))
assert all(checks.values())
