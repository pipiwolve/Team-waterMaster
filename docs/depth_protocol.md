# Pre-specified protocol for the 2026-11-27 run (English version)

This run re-executes the core analysis, robustness checks, extensions X1–X4 and the diagnostics below from the three raw CSV files in a new folder. It does not change RQ1–RQ3 and does not use the historical benchmark to select the final model. The 30,000-row benchmark has been viewed before, so this protocol is not a pre-registration of a new blind test.

## Retained and corrected extensions

- **X1.** B-spline age association on the training rows; local prediction sensitivity that rebuilds all date-derived features; brand random-intercept and random-slope models. Original numeric columns are kept for traceability and interpreted as cross-sectional associations. Optimiser warnings, convergence status, likelihoods and variance diagnostics are saved. A sensitivity curve keeping the month-missing flag and a full-training OLS brand × age model with HC3 intervals are added; no sign is assumed for brand 24. The correlation between brand price level and slope is checked at reference ages 1, 5, 10 and 15 years. The halving scale is a derived quantity under the log-linear model for price + 1 only.
- **X2.** 18,000 training rows are fixed for validation and 72,000 form the sampling pool; sizes 1k, 2k, 5k, 10k, 20k, 40k and 72k; seeds 20261026, 20261027 and 20261028. The original-seed curve is kept, and three-seed means, SD, ranges and every adjacent-size change are added. Bands describe pipeline randomness, not population 95% confidence intervals. LightGBM and ridge are compared as complete recipes, not as a same-input algorithm test.
- **X3.** CQR outside-interval flags, segment rates and relative gaps to the point prediction are kept and described as valuation discrepancies, not proven market mispricing. The damage field is referred to only as code 1.
- **X4.** Spearman table, SVD and SHAP associations are kept; the meaning of the anonymous fields is unknown. The brand column is the training median price within brand. Numerical rank is reported with its tolerance sensitivity; the SHAP share is the sum of per-feature mean absolute contributions.

## D1: 2 × 2 feature removal for the raw-price recipe (RQ1)

Same 90,000 training rows and the same 1,086-tree configuration without new early stopping; target statistics (G3) and the anonymous block (G5) are each kept or removed, giving four cells. The full cell reuses the final model trained in this run; the other three are refitted. On the same 30,000 benchmark cars, RMSE and MAE, the difference from the full model and 600 paired bootstrap intervals are reported. Differences are conditional losses after removal with interactions between blocks, not independent causal contributions or a validation of SHAP.

## D2: CQR calibrated by predicted-price group (RQ3)

Global CQR is compared with a pre-specified five-group Mondrian CQR. Group edges come only from the 20th, 40th, 60th and 80th percentiles of point predictions on each scenario's own training rows; each group needs at least 200 calibration rows, otherwise the global correction is used; scores and the finite-sample order follow the original CQR. Two scenarios are fixed in advance: an internal split of the training data (54k fitting, 18k calibration, 18k evaluation) and the final 90k model with 30k calibration and the 30k historical benchmark. The internal split uses seed 20261026, and hyperparameters and tree counts are inherited, so it is also a retrospective development diagnostic.

All calibration and evaluation predictions, edges, groups and corrections are saved; overall and per-group Wilson 95% intervals, mean and median widths and the 90% interval score (width + 20 × distance outside the interval; lower is better) are reported. The number of groups and the method are not chosen on the benchmark, and the global CQR of the prediction interface is not replaced. Group guarantees still rely on exchangeability and do not cover arbitrary undefined subgroups.
