# AgentWeather Phase 4 Step 5 — Final Test Evaluation Report

## 1. Evaluation Protocol and Dataset Boundaries

- **Test period:** `2025-01-01 00:00:00 UTC` through `2025-12-30 23:00:00 UTC` (`2025` full-year held-out evaluation).
- **Dimensions evaluated:** `8,736` test forecast origins × `24` horizons (`h01`–`h24`) = `209,664` origin-horizon evaluation pairs.
- **Frozen configurations:** Zero retraining, zero hyperparameter tuning, zero test-split calibration, and zero candidate changes after test evaluation.
- **Runtime recovery:** Feature columns (`94`), transforms (`log1p`/`expm1`, `deg_to_sin_cos`/`atan2_mod_360`), and clipping rules were recovered directly from saved `_metadata.json` files.
- **Sign convention for deltas:** `delta = Test - Validation` (negative `delta` means lower error on Test for MAE/RMSE/Brier/LogLoss/Circular MAE; positive `delta` means higher score on Test for R²/ROC-AUC/PR-AUC).

## 2. Overall Test Results vs Validation Summary

| Target | Family / Model | Status | Test Primary Metrics | Validation Comparison (`delta = Test - Val`) |
| :--- | :--- | :--- | :--- | :--- |
| `us_aqi` | `tree/hist_gbr_raw` | `selected_primary` | MAE=9.5544, RMSE=14.5026, R²=0.7523 | Val MAE=8.3803 (+1.1741), Val RMSE=12.5819 (+1.9207), Val R²=0.8295 (-0.0772) |
| `temperature_2m` | `tree/hist_gbr_raw` | `selected_primary` | MAE=1.3571, RMSE=1.8262, R²=0.9311 | Val MAE=1.3508 (+0.0063), Val RMSE=1.7516 (+0.0745), Val R²=0.9333 (-0.0022) |
| `precipitation` | `linear/ridge_log1p` | `selected_co_candidate` | MAE=0.2003, RMSE=0.7509, R²=0.0411, WetMAE=0.7815, DryMAE=0.0762 | Val MAE=0.1695 (+0.0308), Val RMSE=0.6373 (+0.1136), Val R²=0.0452 (-0.0041) |
| `precipitation` | `linear/ridge_raw` | `selected_co_candidate` | MAE=0.2417, RMSE=0.7449, R²=0.0562, WetMAE=0.7696, DryMAE=0.1290 | Val MAE=0.2025 (+0.0392), Val RMSE=0.6318 (+0.1131), Val R²=0.0616 (-0.0054) |
| `rain_flag` | `tree/hist_gbc` | `selected_primary` | Brier=0.1028, LogLoss=0.3254, ROC-AUC=0.8666, PR-AUC=0.5749 | Val Brier=0.0945 (+0.0083), Val LogLoss=0.3056 (+0.0198), Val ROC-AUC=0.8610 (+0.0057), Val PR-AUC=0.5514 (+0.0235) |
| `relative_humidity_2m` | `tree/hist_gbr_raw` | `selected_primary` | MAE=8.6078, RMSE=11.3673, R²=0.7444 | Val MAE=8.1998 (+0.4080), Val RMSE=10.6449 (+0.7224), Val R²=0.7531 (-0.0086) |
| `uv_index` | `tree/hist_gbr_raw` | `selected_primary` | MAE=0.3113, RMSE=0.7184, R²=0.8843 | Val MAE=0.3067 (+0.0045), Val RMSE=0.7601 (-0.0417), Val R²=0.8817 (+0.0026) |
| `wind_speed_10m` | `tree/hist_gbr_raw` | `selected_primary` | MAE=2.4174, RMSE=3.0210, R²=0.3118 | Val MAE=1.9749 (+0.4425), Val RMSE=2.5379 (+0.4831), Val R²=0.3595 (-0.0477) |
| `wind_direction_10m` | `tree/hist_gbr_sincos` | `selected_primary` | CircMAE=30.9254°, CircRMSE=47.0725°, NonCalm=30.9483°, Calm=30.6604° | Val CircMAE=30.6860° (+0.2394°), Val CircRMSE=46.3501° (+0.7224°) |
| `uv_index` | `baseline/seasonal_naive_24h` | `benchmark_mae_contender` | MAE=0.3147, RMSE=0.8459, R²=0.8396 | Val MAE=0.2865 (+0.0281), Val RMSE=0.8246 (+0.0213), Val R²=0.8607 (-0.0212) |

## 3. Target-by-Target Test Evaluation & Horizon Degradation

### 3.1 `us_aqi`
- **`tree/hist_gbr_raw` (selected_primary):** Test MAE=`9.5544` (Val `8.3803`), RMSE=`14.5026` (Val `12.5819`), R²=`0.7523` (Val `0.8295`).
  - Horizon MAE (`h01`→`h24`): h01=6.6778, h06=7.1512, h12=9.3332, h24=13.2730
  - Horizon RMSE (`h01`→`h24`): h01=11.0009, h06=11.9721, h12=13.9080, h24=18.5407

### 3.2 `temperature_2m`
- **`tree/hist_gbr_raw` (selected_primary):** Test MAE=`1.3571` (Val `1.3508`), RMSE=`1.8262` (Val `1.7516`), R²=`0.9311` (Val `0.9333`).
  - Horizon MAE (`h01`→`h24`): h01=1.0381, h06=1.2076, h12=1.3684, h24=1.6016
  - Horizon RMSE (`h01`→`h24`): h01=1.3602, h06=1.6096, h12=1.8356, h24=2.1437

### 3.3 `precipitation`
- **`linear/ridge_log1p` (selected_co_candidate):** Test MAE=`0.2003` (Val `0.1695`), RMSE=`0.7509` (Val `0.6373`), R²=`0.0411` (Val `0.0452`). Wet hours (`36,890` pairs, `>=0.1 mm`): WetMAE=`0.7815` (Val `0.7620`); Dry hours (`172,774` pairs): DryMAE=`0.0762` (Val `0.0614`).
  - Horizon MAE (`h01`→`h24`): h01=0.1886, h06=0.1998, h12=0.2009, h24=0.2036
  - Horizon RMSE (`h01`→`h24`): h01=0.7328, h06=0.7486, h12=0.7517, h24=0.7554
- **`linear/ridge_raw` (selected_co_candidate):** Test MAE=`0.2417` (Val `0.2025`), RMSE=`0.7449` (Val `0.6318`), R²=`0.0562` (Val `0.0616`). Wet hours (`36,890` pairs, `>=0.1 mm`): WetMAE=`0.7696` (Val `0.7504`); Dry hours (`172,774` pairs): DryMAE=`0.1290` (Val `0.1026`).
  - Horizon MAE (`h01`→`h24`): h01=0.2262, h06=0.2413, h12=0.2424, h24=0.2465
  - Horizon RMSE (`h01`→`h24`): h01=0.7170, h06=0.7417, h12=0.7459, h24=0.7521

### 3.4 `rain_flag`
- **`tree/hist_gbc` (selected_primary):** Brier=`0.1028` (Val `0.0945`), LogLoss=`0.3254` (Val `0.3056`), ROC-AUC=`0.8666` (Val `0.8610`), PR-AUC=`0.5749` (Val `0.5514`).
  - Horizon LogLoss (`h01`→`h24`): h01=0.2631, h06=0.3129, h12=0.3304, h24=0.3506
  - Horizon ROC-AUC (`h01`→`h24`): h01=0.9234, h06=0.8792, h12=0.8620, h24=0.8400

### 3.5 `relative_humidity_2m`
- **`tree/hist_gbr_raw` (selected_primary):** Test MAE=`8.6078` (Val `8.1998`), RMSE=`11.3673` (Val `10.6449`), R²=`0.7444` (Val `0.7531`).
  - Horizon MAE (`h01`→`h24`): h01=6.4753, h06=7.7673, h12=8.7369, h24=9.8580
  - Horizon RMSE (`h01`→`h24`): h01=8.3724, h06=10.1704, h12=11.5251, h24=12.9635

### 3.6 `uv_index`
- **`tree/hist_gbr_raw` (selected_primary):** Test MAE=`0.3113` (Val `0.3067`), RMSE=`0.7184` (Val `0.7601`), R²=`0.8843` (Val `0.8817`).
  - Horizon MAE (`h01`→`h24`): h01=0.2858, h06=0.2932, h12=0.3126, h24=0.3312
  - Horizon RMSE (`h01`→`h24`): h01=0.6630, h06=0.6805, h12=0.7194, h24=0.7582
- **`baseline/seasonal_naive_24h` (benchmark_mae_contender):** Test MAE=`0.3147` (Val `0.2865`), RMSE=`0.8459` (Val `0.8246`), R²=`0.8396` (Val `0.8607`).
  - Horizon MAE (`h01`→`h24`): h01=0.3148, h06=0.3148, h12=0.3145, h24=0.3145
  - Horizon RMSE (`h01`→`h24`): h01=0.8460, h06=0.8460, h12=0.8458, h24=0.8458

### 3.7 `wind_speed_10m`
- **`tree/hist_gbr_raw` (selected_primary):** Test MAE=`2.4174` (Val `1.9749`), RMSE=`3.0210` (Val `2.5379`), R²=`0.3118` (Val `0.3595`).
  - Horizon MAE (`h01`→`h24`): h01=2.0188, h06=2.4005, h12=2.4695, h24=2.4800
  - Horizon RMSE (`h01`→`h24`): h01=2.5284, h06=2.9903, h12=3.0863, h24=3.0937

### 3.8 `wind_direction_10m`
- **`tree/hist_gbr_sincos` (selected_primary):** CircMAE=`30.9254°` (Val `30.6860°`), CircRMSE=`47.0725°` (Val `46.3501°`). Non-calm (`192,989` pairs, `>=1.0 km/h`): `30.9483°` (Val `30.8490°`); Calm (`16,675` pairs): `30.6604°` (Val `27.1665°`).
  - Horizon CircMAE (`h01`→`h24`): h01=26.0639, h06=30.3828, h12=31.3879, h24=32.1820

## 4. UV Index: Frozen Tree Candidate vs Seasonal-Naive Benchmark

- **`tree/hist_gbr_raw`:** Test MAE=`0.3113`, RMSE=`0.7184`, R²=`0.8843`.
- **`baseline/seasonal_naive_24h`:** Test MAE=`0.3147`, RMSE=`0.8459`, R²=`0.8396`.
- **Finding:** On the full 2025 year, `tree/hist_gbr_raw` outperforms `seasonal_naive_24h` on RMSE (`0.7184` vs `0.8459`) and R² (`0.8843` vs `0.8396`), while `seasonal_naive_24h` difference on MAE is `-0.0034`.

## 5. Frozen Candidate Artifact Integrity

- Verified `9` frozen candidate entries (`10` `.joblib` models + `10` metadata JSONs) reloaded identically from disk without modification.
