"""Check portability, data identity, saved-model inference and interval reproduction."""
from pathlib import Path
import os,sys,json,hashlib
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
import pandas as pd
import numpy as np
import joblib
from src.inference import PricePredictor
checks={}
path=PROJECT/'data/raw/used_car_train_20200313.csv'
with path.open('rb') as f:checks['training_data_sha256']=hashlib.file_digest(f,'sha256').hexdigest()=='9017216a77a4f4af38f2e433540e4d78c23e3aba0d90eeb1c5fe0ebe551d054e'
data=pd.read_csv(path,sep=' ')
ids=np.load(ROOT/'results/core/split_indices.npz')['test']
raw=data.iloc[ids].reset_index(drop=True)
saved=pd.read_csv(ROOT/'results/core/test_intervals.csv')
predictor=PricePredictor(ROOT)
fresh=predictor.predict(raw.drop(columns='price'))
checks['benchmark_order']=fresh.SaleID.equals(saved.SaleID)
for new,old in [('price_prediction','point'),('CQR_lower_90','CQR_lower'),('CQR_upper_90','CQR_upper')]:
    checks[new+'_matches_saved']=bool(np.allclose(fresh[new],saved[old],atol=1e-6,rtol=0))
changed=raw.iloc[:100].copy();changed['price']=999999
checks['inference_ignores_labels']=bool(np.allclose(predictor.predict(changed).iloc[:,1:],fresh.iloc[:100,1:],atol=1e-6,rtol=0))
baseline_des=joblib.load(ROOT/'models/core/Original_baseline_transform.joblib')
baseline_x=baseline_des.transform(raw)
baseline_saved=pd.read_csv(ROOT/'results/core/test_predictions.csv')
baseline_diffs={}
for model_name,feature_name in [('Original_KNN_k5','knn_full'),('Original_poly_full','poly_full')]:
    model=joblib.load(ROOT/'models/core'/f'{model_name}.joblib')
    prediction=model.predict(baseline_des.columns(baseline_x,feature_name))
    baseline_diffs[model_name]=float(np.max(abs(prediction-baseline_saved[model_name])))
    checks[model_name+'_saved_model_matches']=bool(np.allclose(prediction,baseline_saved[model_name],atol=1e-6,rtol=0))
(ROOT/'results/core/baseline_persistence_check.json').write_text(json.dumps({'n':len(raw),'max_abs_diff':baseline_diffs},indent=2),encoding='utf-8')
del baseline_x,baseline_des,model
for name in ['used_car_testA_20200313.csv','used_car_testB_20200421.csv']:
    d=pd.read_csv(PROJECT/'data/raw'/name,sep=' ')
    checks[name+'_shape']=len(d)==50000 and 'price' not in d and d.SaleID.is_unique
    pred_path=ROOT/'results/unlabelled'/name.replace('.csv','_predictions.csv')
    if pred_path.exists():
        pred=pd.read_csv(pred_path)
        checks[name+'_predictions']=pred.SaleID.equals(d.SaleID) and bool(np.isfinite(pred.iloc[:,1:]).all().all())
    else:
        result=predictor.predict(d.head(100))
        checks[name+'_inference_sample']=len(result)==100
checks={k:bool(v) for k,v in checks.items()}
(ROOT/'results/project_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2));assert all(checks.values()),checks
