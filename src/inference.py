"""Prediction using the frozen point model and separately calibrated CQR models."""
from pathlib import Path
import json
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from .clean import clean

REQUIRED = ['SaleID','name','regDate','model','brand','bodyType','fuelType','gearbox',
            'power','kilometer','notRepairedDamage','regionCode','creatDate'] + [f'v_{i}' for i in range(15)]


class PricePredictor:
    def __init__(self, artifact_root):
        root=Path(artifact_root)
        model_dir=root/'models/core'
        self.features=joblib.load(model_dir/'LightGBM_raw_all_features.joblib')
        self.point=lgb.Booster(model_file=str(model_dir/'LightGBM_raw_all.txt'))
        self.qfeatures=joblib.load(model_dir/'quantile_features.joblib')
        self.lower=lgb.Booster(model_file=str(model_dir/'quantile_0.05.txt'))
        self.upper=lgb.Booster(model_file=str(model_dir/'quantile_0.95.txt'))
        self.correction=json.loads((root/'results/core/interval_calibration.json').read_text(encoding='utf-8'))['CQR_q']

    def predict(self, raw):
        missing=sorted(set(REQUIRED)-set(raw.columns))
        if missing:raise ValueError('Missing columns: '+', '.join(missing))
        if raw.empty or raw.SaleID.isna().any() or not raw.SaleID.is_unique:
            raise ValueError('Input must contain nonempty, unique SaleID values.')
        d=clean(raw.drop(columns=['price'],errors='ignore').reset_index(drop=True),verbose=False)
        x=self.features.transform(d)
        pred=np.maximum(self.point.predict(x,num_threads=4),0)
        qx=self.qfeatures.transform(d)
        a=self.lower.predict(qx,num_threads=4);b=self.upper.predict(qx,num_threads=4)
        lo=np.maximum(np.expm1(np.clip(np.minimum(a,b)-self.correction,0,14)),0)
        hi=np.maximum(np.expm1(np.clip(np.maximum(a,b)+self.correction,0,14)),0)
        out=pd.DataFrame({'SaleID':raw.SaleID.to_numpy(),'price_prediction':pred,
                          'CQR_lower_90':lo,'CQR_upper_90':hi})
        if not np.isfinite(out.iloc[:,1:].to_numpy()).all():raise ValueError('Non-finite predictions.')
        return out
