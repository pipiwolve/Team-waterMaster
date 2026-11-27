"""Apply frozen models to both unlabelled files; do not calculate error scores."""
from pathlib import Path
import os,sys
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
ROOT=Path(os.environ.get('WATERMASTER_RUN_ROOT',str(PROJECT)))
import pandas as pd
from src.inference import PricePredictor
model=PricePredictor(ROOT);out=ROOT/'results/unlabelled';out.mkdir(parents=True,exist_ok=True)
for tag in ['A','B']:
    p=next((PROJECT/'data/raw').glob(f'*test{tag}*'))
    result=model.predict(pd.read_csv(p,sep=' '))
    result.to_csv(out/p.name.replace('.csv','_predictions.csv'),index=False,encoding='utf-8-sig')
    print(f'test {tag}: {len(result):,} rows; no labels, no error scores.')
