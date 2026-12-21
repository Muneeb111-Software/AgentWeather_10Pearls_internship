# AgentWeather Phase 4 Step 4 — Model Comparison and Candidate Selection Report

## 1. Evaluation Scope and Methodology

- **Splits evaluated:** Validation only (`5,088` forecast origins from `2024-06-02 00:00 UTC` to `2024-12-30 23:00 UTC`, `122,112` origin-horizon pairs across `h01`–`h24`).
- **Training reference:** All ML models were fit strictly on post-warmup `TRAIN` (`15,816` origins from `2022-08-12 00:00 UTC` to `2024-05-31 23:00 UTC`, `379,584` long rows × `94` horizon-conditioned features).
- **Test-split isolation:** `features_test` and `targets_test` were never loaded, parsed, or inspected.
- **Metric discipline:**
  - Continuous regression targets (`us_aqi`, `temperature_2m`, `relative_humidity_2m`, `uv_index`, `wind_speed_10m`): MAE, RMSE, and R².
  - Zero-inflated precipitation (`precipitation`): MAE, RMSE, R², plus wet-hour MAE (`>= 0.1 mm`, `18,840` validation pairs) and dry-hour MAE (`< 0.1 mm`, `103,272` validation pairs).
  - Probabilistic rain event (`rain_flag`): Brier score, log loss, ROC-AUC, and PR-AUC.
  - Circular direction (`wind_direction_10m`): Circular angular MAE and RMSE over `[0, 180°]` errors, plus non-calm (`116,706` hours, `>= 1.0 km/h`) and calm (`5,406` hours, `< 1.0 km/h`) diagnostics.

## 2. Executive Candidate Summary

| Target | Status | Selected Candidate | Family | Key Validation Metrics |
| :--- | :--- | :--- | :--- | :--- |
| `us_aqi` | `selected_primary` | `hist_gbr_raw` | `tree` | MAE=8.3803, RMSE=12.5819, R²=0.8295 |
| `temperature_2m` | `selected_primary` | `hist_gbr_raw` | `tree` | MAE=1.3508, RMSE=1.7516, R²=0.9333 |
| `precipitation` | `selected_co_candidate` | `ridge_log1p` | `linear` | MAE=0.1695, RMSE=0.6373, R²=0.0452, WetMAE=0.7620, DryMAE=0.0614 |
| `precipitation` | `selected_co_candidate` | `ridge_raw` | `linear` | MAE=0.2025, RMSE=0.6318, R²=0.0616, WetMAE=0.7504, DryMAE=0.1026 |
| `rain_flag` | `selected_primary` | `hist_gbc` | `tree` | Brier=0.0945, LogLoss=0.3056, ROC-AUC=0.8610, PR-AUC=0.5514 |
| `relative_humidity_2m` | `selected_primary` | `hist_gbr_raw` | `tree` | MAE=8.1998, RMSE=10.6449, R²=0.7531 |
| `uv_index` | `selected_primary` | `hist_gbr_raw` | `tree` | MAE=0.3067, RMSE=0.7601, R²=0.8817 |
| `wind_speed_10m` | `selected_primary` | `hist_gbr_raw` | `tree` | MAE=1.9749, RMSE=2.5379, R²=0.3595 |
| `wind_direction_10m` | `selected_primary` | `hist_gbr_sincos` | `tree` | CircMAE=30.6860°, CircRMSE=46.3501°, NonCalm=30.8490° |

> **Note on inconclusive / nuanced targets:**
> - **`precipitation`**: Validation evidence does not justify forcing a single winner between `linear/ridge_log1p` (best overall MAE and dry-hour MAE) and `linear/ridge_raw` (best RMSE, R², and wet-hour MAE across all 24 horizons). Both linear models are frozen as co-candidates.
> - **`uv_index`**: `tree/hist_gbr_raw` wins RMSE (`0.7601` vs `0.8246`) and R² (`0.8817` vs `0.8607`) across `24/24` horizons and dramatically outperforms linear `ridge_raw` (`RMSE=1.3918`). However, `baseline/seasonal_naive_24h` retains lower overall MAE (`0.2865` vs `0.3067`) and wins `22/24` horizons (`h03`–`h24`, tied with `persistence` at `h24`) by reproducing exact `0.0` values during nighttime hours. `hist_gbr_raw` is selected as the ML candidate with `seasonal_naive_24h` flagged as an unresolved MAE-criterion benchmark.

## 3. Cross-Horizon (`h01`–`h24`) Findings and Diagnostics

1. **Shared `h01` Persistence Effect:** Because both linear and tree models share one horizon-conditioned parameter set across `h01`–`h24`, `baseline/persistence` wins `h01` MAE on six continuous targets (`us_aqi` `3.2738`, `temperature_2m` `0.8755`, `precipitation` MAE `0.1537`, `relative_humidity_2m` `3.9689`, `wind_speed_10m` `1.5212`, `wind_direction_10m` `26.2009°`) before decaying rapidly from `h02` onward. From `h02` through `h24`, learned ML models dominate.
2. **Consistent Tree Advantage on Non-Linear Targets:** Gradient-boosted trees (`HistGradientBoosting*`) win `21–24/24` horizons on primary metrics for `us_aqi`, `temperature_2m`, `rain_flag` (ROC-AUC `24/24`), `relative_humidity_2m`, `uv_index` (RMSE `24/24`), `wind_speed_10m`, and `wind_direction_10m`.
3. **Horizon Degradation Behavior:** Error grows monotonically and smoothly with lead time on `us_aqi`, `temperature_2m`, `relative_humidity_2m`, `rain_flag`, `wind_speed_10m`, and `wind_direction_10m` without abrupt erratic spikes.
4. **Unstable or Suboptimal Configurations Observed:**
   - `tree/hist_gbr_raw` on `precipitation` produces negative R² (`-0.0092`) overall and degrades further from `h12` (`-0.0056`) to `h24` (`-0.0543`); applying `log1p`/`expm1` (`hist_gbr_log1p`) stabilizes R² (`0.0343`), but still trails linear models.
   - `linear/ridge_log1p` worsens `us_aqi` (`MAE 13.3448` vs `12.5998`, `R² 0.6093` vs `0.6679`) and raises `wind_speed_10m` RMSE (`2.8351` vs `2.7776`).
   - `linear/logistic_regression_balanced` marginally increases PR-AUC at `h01` and `h09`–`h13` (`+0.001..+0.013`) while degrading Brier score (`0.1520` vs `0.0957`) and log loss (`0.4663` vs `0.3134`), making it unsuitable for calibrated rain probability forecasting.
   - `linear/ridge_raw` fails on `uv_index` (`MAE 0.9502`, `RMSE 1.3918`, `R² 0.6033`) because a global linear function of cyclic target-hour terms cannot represent the clipped half-wave diurnal UV curve.

## 4. Target-by-Target Comparison and Rationale

### 4.1 `us_aqi` — Selected: `tree / hist_gbr_raw`
- **Validation metrics:** MAE `8.3803`, RMSE `12.5819`, R² `0.8295` vs `linear/ridge_raw` (`12.5998 / 17.5593 / 0.6679`), `linear/ridge_log1p` (`13.3448 / 19.0459 / 0.6093`), `seasonal_naive_24h` (`12.9066 / 18.3079 / 0.6390`), `persistence` (`16.3589 / 26.6086 / 0.2375`).
- **Horizon progression (`hist_gbr_raw` MAE):** h01=5.9956, h06=6.2813, h12=8.2091, h24=11.4458. Wins `23/24` horizons (`h02`–`h24`) on both MAE and RMSE.
- **Why selected & alternatives:** `hist_gbr_raw` captures non-linear interactions among PM2.5, PM10, boundary-layer ventilation, and diurnal PKT cycles, cutting MAE by `33.5%` relative to `ridge_raw`. `ridge_log1p` degraded accuracy and `seasonal_naive_24h` lacks trend adaptation.
- **Pros / Cons & uncertainty:** Strongest accuracy across nearly the full 24-hour window; higher persistence error only at `h01` (`5.9956` vs `3.2738`) and trained on CAMS Global estimates rather than local ground stations.

### 4.2 `temperature_2m` — Selected: `tree / hist_gbr_raw`
- **Validation metrics:** MAE `1.3508`, RMSE `1.7516`, R² `0.9333` vs `seasonal_naive_24h` (`1.5020 / 2.0774 / 0.9062`), `linear/ridge_raw` (`1.6399 / 2.0839 / 0.9056`), `persistence` (`3.1631 / 4.0594 / 0.6418`).
- **Horizon progression (`hist_gbr_raw` MAE):** h01=1.1533, h06=1.2547, h12=1.3374, h24=1.5237. Wins `21/24` horizons on MAE (`persistence` wins `h01` and ties `seasonal_naive_24h` at `h24` with `1.5011` vs `1.5237`; `seasonal_naive_24h` edges `h23`) and `23/24` on RMSE.
- **Why selected & alternatives:** Unlike `ridge_raw`, which trailed `seasonal_naive_24h` slightly on overall MAE, `hist_gbr_raw` captures non-linear radiative/diurnal warming and beats every baseline and linear model overall.
- **Pros / Cons & uncertainty:** Smooth degradation (`1.15°C` at `h01` to `1.52°C` at `h24`); slight `h24` MAE parity with `seasonal_naive_24h` reflects seasonal transition regimes between validation months (`Jun–Dec 2024`).

### 4.3 `precipitation` — Inconclusive: Co-Candidates `linear / ridge_log1p` & `linear / ridge_raw`
- **Validation metrics:**
  - `linear/ridge_log1p`: MAE `0.1695`, RMSE `0.6373`, R² `0.0452`, WetMAE `0.7620`, DryMAE `0.0614`
  - `linear/ridge_raw`: MAE `0.2025`, RMSE `0.6318`, R² `0.0616`, WetMAE `0.7504`, DryMAE `0.1026`
  - `tree/hist_gbr_log1p`: MAE `0.1802`, RMSE `0.6410`, R² `0.0343`, WetMAE `0.7749`, DryMAE `0.0717`
  - `tree/hist_gbr_raw`: MAE `0.2180`, RMSE `0.6552`, R² `-0.0092`, WetMAE `0.7918`, DryMAE `0.1133`
  - Baselines: `persistence` (`MAE 0.2182, RMSE 0.8496, R² -0.6968`), `seasonal_naive_24h` (`MAE 0.2278, RMSE 0.8848, R² -0.8404`).
- **Horizon progression:** `ridge_log1p` MAE (h01=0.1573, h06=0.1680, h12=0.1701, h24=0.1730) wins `23/24` horizons on MAE and `24/24` on DryMAE; `ridge_raw` RMSE (h01=0.6010, h06=0.6314, h12=0.6334, h24=0.6410) wins `24/24` horizons on both RMSE and WetMAE.
- **Why co-candidates & remaining uncertainty:** Neither linear model dominates both error regimes. Heavy zero-inflation (`103,272` dry hours vs `18,840` wet hours) causes `ridge_log1p` to shrink small dry-hour false positives (best overall/dry MAE) while compressing intense rain events (`WetMAE 0.7620` vs `0.7504`); `ridge_raw` preserves larger conditional means (best RMSE, R², WetMAE) at the cost of higher dry-hour drizzle bias. Both outperform both tree models on overall validation metrics, and low R² (`<= 0.062`) confirms precipitation intensity remains inherently difficult.

### 4.4 `rain_flag` — Selected: `tree / hist_gbc`
- **Validation metrics:** `tree/hist_gbc` achieves Brier `0.0945`, LogLoss `0.3056`, ROC-AUC `0.8610`, PR-AUC `0.5514` vs `linear/logistic_regression` (`0.0957 / 0.3134 / 0.8507 / 0.5335`), `linear/logistic_regression_balanced` (`0.1520 / 0.4663 / 0.8524 / 0.5329`), and best baseline `rain_climatology_pkt_hourly` (`0.1259 / 0.4125 / 0.6517 / 0.2363`).
- **Horizon progression (`hist_gbc` LogLoss / ROC-AUC):** LogLoss (h01=0.2517, h06=0.2932, h12=0.3071, h24=0.3317), ROC-AUC (h01=0.9168, h06=0.8755, h12=0.8603, h24=0.8279).
- **Horizon caveat & alternatives:** `hist_gbc` wins `24/24` horizons on ROC-AUC, `21/24` on LogLoss, `18/24` on Brier score, and `18/24` on PR-AUC. Unweighted `logistic_regression` is slightly better at mid-range horizons `h07`–`h12` on Brier (`0.0919..0.0945` vs `0.0926..0.0956`) and `h09`–`h11` on LogLoss (`0.3018..0.3051` vs `0.3022..0.3062`), making it a credible parametric fallback; `logistic_regression_balanced` is rejected due to severe probability miscalibration.

### 4.5 `relative_humidity_2m` — Selected: `tree / hist_gbr_raw`
- **Validation metrics:** MAE `8.1998`, RMSE `10.6449`, R² `0.7531` vs `linear/ridge_raw` (`9.0050 / 11.3622 / 0.7187`), `seasonal_naive_24h` (`9.4230 / 12.9485 / 0.6346`), `persistence` (`11.9064 / 15.3644 / 0.4856`).
- **Horizon progression (`hist_gbr_raw` MAE):** h01=6.2063, h06=7.5131, h12=8.3980, h24=9.2626. Wins `23/24` horizons (`h02`–`h24`) on both MAE and RMSE.
- **Why selected & uncertainty:** Captures coupled temperature-dewpoint-precipitation non-linearities cleanly; bounds clipped safely to `[0, 100]`.

### 4.6 `uv_index` — Selected ML Candidate: `tree / hist_gbr_raw` (with MAE Caveat vs `seasonal_naive_24h`)
- **Validation metrics:** `tree/hist_gbr_raw` achieves MAE `0.3067`, RMSE `0.7601`, R² `0.8817` vs `seasonal_naive_24h` (`MAE 0.2865, RMSE 0.8246, R² 0.8607`), `linear/ridge_raw` (`0.9502 / 1.3918 / 0.6033`), and `persistence` (`1.8981 / 3.0072 / -0.8523`).
- **Horizon progression (`hist_gbr_raw`):** RMSE (h01=0.7123, h06=0.7473, h12=0.7556, h24=0.7917) wins `24/24` horizons; MAE (h01=0.2865, h06=0.2979, h12=0.3073, h24=0.3205) wins `h01`–`h02` while `seasonal_naive_24h` wins `h03`–`h24` (`~0.2865`, tying `persistence` at `h24`).
- **Why selected & remaining uncertainty:** `hist_gbr_raw` resolves linear underfitting (`R² 0.8817` vs `0.6033`) and reduces large daytime cloud-attenuation errors (`RMSE 0.7601` vs `0.8246`, winning `24/24` horizons). Its `+0.020` MAE gap vs `seasonal_naive_24h` likely stems from tiny non-zero residual predictions during nighttime hours when true UV is exact zero; `seasonal_naive_24h` remains a competitive zero-cost MAE benchmark.

### 4.7 `wind_speed_10m` — Selected: `tree / hist_gbr_raw`
- **Validation metrics:** MAE `1.9749`, RMSE `2.5379`, R² `0.3595` vs `linear/ridge_raw` (`2.1860 / 2.7776 / 0.2328`), `linear/ridge_log1p` (`2.1675 / 2.8351 / 0.2007`), `seasonal_naive_24h` (`2.2994 / 3.1615 / 0.0061`), `persistence` (`3.0690 / 4.0000 / -0.5910`).
- **Horizon progression (`hist_gbr_raw` MAE):** h01=1.7107, h06=1.9604, h12=2.0079, h24=2.0231. Wins `23/24` horizons (`h02`–`h24`) on both MAE and RMSE.
- **Why selected & uncertainty:** Substantial non-linear R² gain (`0.3595` vs `0.2328` linear / `0.0061` seasonal naive); moderate absolute R² reflects local gust/terrain stochasticity in Abbottabad.

### 4.8 `wind_direction_10m` — Selected: `tree / hist_gbr_sincos`
- **Validation metrics:** Circular MAE `30.6860°`, Circular RMSE `46.3501°` (`non_calm=30.8490°`, `calm=27.1665°`) vs `linear/ridge_sincos` (`34.5459° / 49.9178°`), `seasonal_naive_24h` (`37.0971° / 55.4743°`), and `persistence` (`80.4833° / 100.0907°`).
- **Horizon progression (`hist_gbr_sincos` CircMAE):** h01=26.8557, h06=30.4815, h12=30.9805, h24=31.6054. Wins `23/24` horizons on circular MAE (`persistence` wins `h01` at `26.2009°`) and `24/24` horizons on circular RMSE.
- **Why selected & uncertainty:** Separate `sin(theta)` and `cos(theta)` tree regressors preserve circular wrap-around geometry (`atan2` mod `360`) and improve directional accuracy by `~3.86°` over `ridge_sincos` and `~6.41°` over `seasonal_naive_24h`.

## 5. Frozen Candidate Configurations (Verified Against Disk Artifacts)

| Target | Model | Status | Artifact Path(s) | Metadata Path(s) | Transform / Inverse | Output Constraints |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `us_aqi` | `hist_gbr_raw` | `selected_primary` | `models/phase4/tree/us_aqi/hist_gbr_raw.joblib` | `models/phase4/tree/us_aqi/hist_gbr_raw_metadata.json` | `none` / `none` | `none` (`min=None`, `max=None`) |
| `temperature_2m` | `hist_gbr_raw` | `selected_primary` | `models/phase4/tree/temperature_2m/hist_gbr_raw.joblib` | `models/phase4/tree/temperature_2m/hist_gbr_raw_metadata.json` | `none` / `none` | `none` (`min=None`, `max=None`) |
| `precipitation` | `ridge_log1p` | `selected_co_candidate` | `models/phase4/linear/precipitation/ridge_log1p.joblib` | `models/phase4/linear/precipitation/ridge_log1p_metadata.json` | `log1p` / `expm1` | `clip >= 0.0` (`min=0.0`, `max=None`) |
| `precipitation` | `ridge_raw` | `selected_co_candidate` | `models/phase4/linear/precipitation/ridge_raw.joblib` | `models/phase4/linear/precipitation/ridge_raw_metadata.json` | `none` / `none` | `clip >= 0.0` (`min=0.0`, `max=None`) |
| `rain_flag` | `hist_gbc` | `selected_primary` | `models/phase4/tree/rain_flag/hist_gbc.joblib` | `models/phase4/tree/rain_flag/hist_gbc_metadata.json` | `none` / `none` | `predict_proba[:, pos_class_idx]` (`min=None`, `max=None`) |
| `relative_humidity_2m` | `hist_gbr_raw` | `selected_primary` | `models/phase4/tree/relative_humidity_2m/hist_gbr_raw.joblib` | `models/phase4/tree/relative_humidity_2m/hist_gbr_raw_metadata.json` | `none` / `none` | `clip [0.0, 100.0]` (`min=0.0`, `max=100.0`) |
| `uv_index` | `hist_gbr_raw` | `selected_primary` | `models/phase4/tree/uv_index/hist_gbr_raw.joblib` | `models/phase4/tree/uv_index/hist_gbr_raw_metadata.json` | `none` / `none` | `clip >= 0.0` (`min=0.0`, `max=None`) |
| `wind_speed_10m` | `hist_gbr_raw` | `selected_primary` | `models/phase4/tree/wind_speed_10m/hist_gbr_raw.joblib` | `models/phase4/tree/wind_speed_10m/hist_gbr_raw_metadata.json` | `none` / `none` | `clip >= 0.0` (`min=0.0`, `max=None`) |
| `wind_direction_10m` | `hist_gbr_sincos` | `selected_primary` | `models/phase4/tree/wind_direction_10m/hist_gbr_sin.joblib`<br>`models/phase4/tree/wind_direction_10m/hist_gbr_cos.joblib` | `models/phase4/tree/wind_direction_10m/hist_gbr_sin_metadata.json`<br>`models/phase4/tree/wind_direction_10m/hist_gbr_cos_metadata.json` | `deg_to_sin_cos` / `atan2_mod_360` | `normalize [0, 360)` (`min=None`, `max=None`) |

### Frozen Hyperparameters & Training Lineage

- All `tree` candidates use `learning_rate=0.05`, `max_iter=150`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42` (`n_features=94`, `n_train_origins=15816`, `n_val_origins=5088`).
- Both `precipitation` linear co-candidates (`ridge_log1p`, `ridge_raw`) use `StandardScaler` + `Ridge(alpha=10.0, random_state=42)` (`n_features=94`, `n_train_origins=15816`, `n_val_origins=5088`).
