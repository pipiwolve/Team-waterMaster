"""Audit all three source tables; exploratory plots use only proper-training rows."""
from pathlib import Path
import os,sys,json,hashlib
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
os.environ['MPLCONFIGDIR']=str(ROOT/'logs/matplotlib-cache')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.clean import clean
from src.features import add_time_features
R=ROOT/'results/data'
R.mkdir(parents=True,exist_ok=True)
summaries=[];fields=[]
for path in sorted((PROJECT/'data/raw').glob('*.csv')):
    d=pd.read_csv(path,sep=' ')
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    summaries.append({'file':path.name,'rows':len(d),'columns':len(d.columns),
                      'has_price':'price' in d,'duplicate_SaleID':int(d.SaleID.duplicated().sum()),'sha256':sha})
    for c in d:
        fields.append({'file':path.name,'field':c,'dtype':str(d[c].dtype),'missing_n':int(d[c].isna().sum()),
                       'dash_sentinel_n':int(d[c].astype(str).eq('-').sum()),'distinct_n':int(d[c].nunique())})
pd.DataFrame(summaries).to_csv(R/'source_files.csv',index=False)
pd.DataFrame(fields).to_csv(R/'field_audit.csv',index=False)
d=pd.read_csv(PROJECT/'data/raw/used_car_train_20200313.csv',sep=' ')
idx=np.random.default_rng(20261026).permutation(len(d))[:90000]
t=d.iloc[idx];c=clean(t,verbose=False);age=add_time_features(c).age_years
stats={'exploration_rows':len(t),'raw_price_skew':float(t.price.skew()),'log1p_price_skew':float(np.log1p(t.price).skew()),
       'price_quantiles':{str(k):float(v) for k,v in t.price.quantile([0,.25,.5,.75,.95,1]).items()},
       'cleaning_training_only':c.attrs['clean_log'],'duplicate_rows_train':int(t.duplicated().sum())}
(R/'training_summary.json').write_text(json.dumps(stats,indent=2,default=str),encoding='utf-8')
# Figures are produced centrally by scripts/final_figures.py (fig01 uses these training rows).
print(json.dumps(summaries,indent=2))
