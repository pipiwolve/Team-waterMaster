# Team waterMaster — Code Appendix

DSC5001 Statistical Machine Learning I · Predicting Used-Car Prices · 27 November 2026

This folder holds all source code behind the results, figures, slides and appendix. The technical appendix
documents the protocol, model settings, formulas and every reported number.

## Members

Team waterMaster. The responsibilities below match Table 22 in the 27 November 2026 appendix.

| Member | UID | Responsibility | Related modules |
|---|---|---|---|
| 郑奕 Yi Zheng | 60901579 | Ablation, error groups | Feature removal, group tables, coverage |
| 韦冰清 Wei Bingqing | 60961670 | Problem framing, EDA, target transformation | Data audit, exploratory figures, raw/log comparison |
| 蒋佳宁 JIANG Jianing | 60694410 | KNN, interactions, model comparison, learning curves | Core comparison, controlled experiments, learning curves (X2) |
| 陈鹏健 CHEN Pengjian | 60214097 | Cleaning, encoding, linear and regularised models | `src`, linear baselines, split and encoding checks |

## Layout

| Path | Purpose |
|---|---|
| `run_project.py` | Single entry point: `all`, `core`, `research`, `verify`, `report` |
| `src/` | Cleaning (`clean.py`), feature groups BASE/G1–G5 with in-fold encoders (`features.py`), saved-model inference (`inference.py`) |
| `legacy_src/` | Original proposal baselines (KNN inputs, polynomial interactions) |
| `scripts/data_audit.py` | Audit of the three raw files and the 90,000 training rows |
| `scripts/train_evaluate.py` | Five-fold CV, frozen model selection, final fits, CQR intervals, TreeSHAP |
| `scripts/robustness.py` | Controlled algorithm/data/feature comparison, date split, group errors and coverage |
| `scripts/age_association.py` | Conditional age association with HC3 errors |
| `scripts/extended_research.py`, `research_extensions.py` | Extensions X1–X4 (age curves, brand models, learning curves, interval flags, v-features) |
| `scripts/research_depth.py` | D1 2 × 2 feature removal and D2 group-wise CQR; protocol in `docs/depth_protocol.md` |
| `scripts/verify_*.py`, `check_encoding.py` | Independent recomputation of metrics, splits, predictions and file encodings |
| `scripts/final_figures.py` | The 11 figures (one chart type each) → `figures/final`, plus a black-text set for the appendix |
| `scripts/build_final_deck.js` | 10-slide PowerPoint; speaker notes in `presentation/notes_source.json` |
| `scripts/build_appendix.js` | This appendix as a Word file (Times New Roman, native equations) |
| `predict.py`, `scripts/predict_unlabelled.py` | Price and 90% interval for new listings with the saved model |
| `scripts/package_delivery.py`, `save_baselines.py` | Packaging with SHA-256 manifest; saving original baselines |

## Data

The raw CSV files are not bundled (about 90 MB). Download the Tianchi "Used Car Price Prediction" dataset
(ID 220539, https://tianchi.aliyun.com/dataset/220539) and place these files in `data/raw/`:
`used_car_train_20200313.csv`, `used_car_testA_20200313.csv`, `used_car_testB_20200421.csv`.
Files are separated by a single space; see `data/README_data.md`.

## Run (Python 3.12)

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use "source .venv/bin/activate" on macOS/Linux
pip install -r requirements.txt
python run_project.py all --output runs/reproduction --threads 4   # data -> models -> results -> figures
python run_project.py verify --output runs/reproduction             # independent checks only
python predict.py --input data/raw/used_car_testA_20200313.csv --output runs/testA.csv --artifact-root runs/reproduction
npm install docx pptxgenjs
node scripts/build_final_deck.js && node scripts/build_appendix.js # slides and appendix (run from this folder)
```

Seed 20261026 fixes the 90,000 / 30,000 / 30,000 split. With four threads the core stage takes about 8 minutes and the
robustness stage about 4 minutes; the extensions take longer. Models, per-car predictions and result tables are written to the
`--output` folder and are not included here because of their size.
