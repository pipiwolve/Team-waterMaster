"""Predict local rows; no labels required and no network submission."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import pandas as pd
from src.inference import PricePredictor

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--artifact-root',type=Path,default=ROOT)
p.add_argument('--overwrite',action='store_true')
a=p.parse_args()
if a.output.exists() and not a.overwrite:p.error('Output exists. Use a new name or --overwrite.')
raw=pd.read_csv(a.input,sep=' ')
out=PricePredictor(a.artifact_root).predict(raw)
a.output.parent.mkdir(parents=True,exist_ok=True)
out.to_csv(a.output,index=False,encoding='utf-8-sig')
print(f'Saved {len(out):,} predictions to {a.output}')
