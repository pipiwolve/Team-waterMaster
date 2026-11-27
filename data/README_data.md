# Data notes

Source: Tianchi "Used Car Price Prediction" (dataset ID 220539), https://tianchi.aliyun.com/dataset/220539, as recorded in the original proposal.

| File | Rows | Columns | Use |
|---|---:|---:|---|
| used_car_train_20200313.csv | 150,000 | 31 | Only file with price: training, calibration and internal benchmark |
| used_car_testA_20200313.csv | 50,000 | 30 | Unlabelled: schema check and demonstration predictions only |
| used_car_testB_20200421.csv | 50,000 | 30 | Unlabelled: schema check and demonstration predictions only |

Read with `pd.read_csv(path, sep=' ')`. Use a single space as the separator; a whitespace regular expression would shift columns where categorical fields are empty. File hashes are written to `results/data/source_files.csv` by `scripts/data_audit.py`.

Fields: SaleID is the row identifier; price is the target in the dataset's own units; name, model and brand are anonymised codes; regDate and creatDate are registration and listing dates; bodyType, fuelType, gearbox and notRepairedDamage are categorical; power is engine power; kilometer is mileage (in units of 10,000 km according to the source); regionCode is a region code; seller and offerType are (nearly) constant; v_0 to v_14 are numeric fields of unknown meaning. Code meanings are not inferred from prices.

Cleaning (`src/clean.py`): registration month 00 is set to 01 with a flag; power 0 is set to missing and power above 600 is capped, both flagged; damage "-" is set to missing; SaleID is never used as an input. name is used only through frequency and target statistics fitted inside training folds. All target statistics, PCA and scaling are fitted on training rows only. None of the files contains a duplicated SaleID; training prices range from 11 to 99,999. Predictions for test sets A and B are not accuracy results because those files have no labels.
