"""Behavioural checks for the target-encoding isolation used by this run."""
import os
from pathlib import Path
import argparse
import sys
PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('WATERMASTER_RUN_ROOT', str(PROJECT)))
sys.path.insert(0,str(PROJECT))
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=PROJECT/'data/raw/used_car_train_20200313.csv')
p.add_argument('--deps',type=Path)
a=p.parse_args()
if a.deps:sys.path.insert(0,str(a.deps.resolve()))
import numpy as np
import pandas as pd
from src.clean import clean
from src.features import FeatureBuilder
d=clean(pd.read_csv(a.data,sep=' ',nrows=1500),verbose=False)
tr,va=d.iloc[:1000].copy(),d.iloc[1000:].copy()
fb=FeatureBuilder()
x=fb.fit_transform(tr)
before=fb.transform(va)
va['price']=va.price*17+100000
after=fb.transform(va)
pd.testing.assert_frame_equal(before,after)
changed=tr.copy()
changed.loc[changed.index[42],'price']*=100
xc=FeatureBuilder().fit_transform(changed)
pd.testing.assert_series_equal(x.iloc[42],xc.iloc[42])
assert not {'price','SaleID'} & set(x.columns)
print('PASS: validation prices do not affect validation features.')
print('PASS: a training row does not see its own price in its OOF encoding.')
print('PASS: price and SaleID are absent from model matrices.')
