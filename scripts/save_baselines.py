"""Rebuild and persist baseline estimators, verifying against saved per-car results."""
from pathlib import Path
import os,sys,json
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
import joblib,numpy as np,pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits
from legacy_src.design import Designer
d=pd.read_csv(PROJECT/'data/raw/used_car_train_20200313.csv',sep=' ')
z=np.load(ROOT/'results/core/split_indices.npz');tr=z['train'];te=z['test'];des=Designer()
with threadpool_limits(limits=4):
    xt=des.fit_transform(d.iloc[tr]);xv=des.transform(d.iloc[te])
    take=np.random.default_rng(20261026).choice(len(tr),size=20000,replace=False)
    knn=KNeighborsRegressor(n_neighbors=5,algorithm='ball_tree',n_jobs=4).fit(des.columns(xt,'knn_full')[take],d.price.iloc[tr].to_numpy()[take])
    poly=LinearRegression().fit(des.columns(xt,'poly_full'),d.price.iloc[tr])
    saved=pd.read_csv(ROOT/'results/core/test_predictions.csv')
    diffs={}
    for label,model,feature in [('Original_KNN_k5',knn,'knn_full'),('Original_poly_full',poly,'poly_full')]:
        pred=model.predict(des.columns(xv,feature))
        diffs[label]=float(np.max(abs(pred-saved[label])))
        assert np.allclose(pred,saved[label],atol=1e-6,rtol=0),(label,diffs[label])
        joblib.dump(model,ROOT/'models/core'/f'{label}.joblib')
    joblib.dump(des,ROOT/'models/core/Original_baseline_transform.joblib')
(ROOT/'results/core/baseline_persistence_check.json').write_text(json.dumps(diffs,indent=2),encoding='utf-8')
print(json.dumps(diffs,indent=2))
