"""Supplement: adjusted cross-sectional age association, NOT causal depreciation."""
from pathlib import Path
import argparse
import json
import os
import sys
PROJECT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
sys.path.insert(0,str(PROJECT))
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=PROJECT/'data/raw/used_car_train_20200313.csv')
p.add_argument('--deps',type=Path)
a=p.parse_args()
if a.deps:sys.path.insert(0,str(a.deps.resolve()))
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MPLCONFIGDIR']=str(ROOT/'logs'/'core'/'matplotlib-cache')
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from threadpoolctl import threadpool_limits
from src.clean import clean,V_COLS
from src.features import add_time_features
raw=pd.read_csv(a.data,sep=' ')
idx=np.random.default_rng(20261026).permutation(len(raw))[:90000]
df=clean(raw,verbose=False).iloc[idx]
D=pd.DataFrame({'log_price':np.log1p(df.price),'age':add_time_features(df).age_years,
    'kilometer':df.kilometer,'log_power':np.log1p(df.power),
    'power_missing':df.power.isna().astype(int),
    'damage_code1':(df.notRepairedDamage==1).astype(int),
    'damage_missing':df.notRepairedDamage.isna().astype(int)},index=df.index)
for c in ['gearbox','bodyType','fuelType','brand']:D[c]=df[c].fillna(-1).astype(str)
D['log_power']=D.log_power.fillna(D.log_power.median())
D=pd.concat([D,df[V_COLS]],axis=1).dropna(subset=['age'])
formula='log_price ~ age + kilometer + log_power + power_missing + damage_code1 + damage_missing + C(gearbox) + C(bodyType) + C(fuelType) + C(brand)'
rows=[]
with threadpool_limits(limits=2):
    for label,f in [('without_v',formula),('with_v',formula+' + '+' + '.join(V_COLS))]:
        m=smf.ols(f,D).fit(cov_type='HC3')
        for term in ['age','kilometer','damage_code1']:
            b=float(m.params[term]);se=float(m.bse[term])
            rows.append({'specification':label,'term':term,'n':int(m.nobs),'beta_log1p':b,
                'se_HC3':se,'associated_pct_change_in_price_plus_one':100*np.expm1(b),
                'CI95_lower_pct':100*np.expm1(b-1.96*se),'CI95_upper_pct':100*np.expm1(b+1.96*se)})
pd.DataFrame(rows).to_csv(ROOT/'results'/'core'/'age_association_HC3.csv',index=False)
df.groupby('notRepairedDamage',dropna=False).price.agg(['count','median','mean']).to_csv(ROOT/'results'/'core'/'damage_codes_descriptive.csv')
v=df[V_COLS].to_numpy()
z=(v-v.mean(0))/v.std(0)
sv=np.linalg.svd(z,compute_uv=False)
out={'numerical_rank_v_block_at_relative_tolerance_1e_6':int((sv>sv[0]*1e-6).sum()),
    'relative_smallest_singular_values':(sv[-3:]/sv[0]).tolist(),
    'interpretation':'Cross-sectional adjusted association only. Not a within-car causal annual depreciation rate.',
    'damage_coding':'Codes 0 and 1 retained; lower observed price does not verify semantic coding.'}
(ROOT/'results'/'core'/'association_notes.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(pd.DataFrame(rows).to_string(index=False))
print(json.dumps(out,indent=2))
