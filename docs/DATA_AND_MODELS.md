# Data and Models

[Back to the project README](../README.md) · [Architecture](ARCHITECTURE.md) · [Local Deployment](LOCAL_DEPLOYMENT.md) · [Development](DEVELOPMENT.md)

## Historical dataset

The current merged Abbottabad base dataset contains **29,880 hourly records** from **2022-08-05 through 2025-12-31**. Timestamps are UTC. The validated base schema contains 15 columns, including time, weather variables, PM2.5/PM10, US AQI, UV fields, and the rain label.

The original processed file is local and excluded from Git:

```text
data\processed\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv
```

The public historical-dashboard package is a byte-identical copy at:

```text
deployment_data\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv
```

The dashboard prefers the local processed file and uses the packaged copy only when the local file is absent. The deployment copy is intended for public historical demonstration; anyone who can access a public dashboard can see the data displayed by it.

## Sources and provenance

| Data | Source | Interpretation |
|---|---|---|
| Historical weather | Open-Meteo Archive | Archived weather series for the project location |
| Air-quality pollutants, AQI, and UV | [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), using CAMS Global | Atmospheric model estimates, not local ground-station measurements |

Weather attribution: **Weather data by Open-Meteo.com** ([source](https://open-meteo.com/)). The historical weather data has been processed and combined. **License: CC BY 4.0** ([license](https://creativecommons.org/licenses/by/4.0/)).

Air-quality and UV attribution: These historical values were obtained through the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) using CAMS Global atmospheric model estimates, not ground-station measurements. **Contains modified [Copernicus Atmosphere Monitoring Service](https://atmosphere.copernicus.eu/) Information 2022–2025.** **Neither the European Commission nor ECMWF is responsible for any use that may be made of the information.** No redistribution license or permission is asserted for these values.

The data pipeline validates hourly continuity, timestamp alignment, schema, completeness, and selected physical/binary constraints. The rain label `rain_flag` is derived from the precipitation series using the configured 0.1 mm threshold.

## Forecast targets

The intended forecast contract is eight values for each of 24 hourly horizons (`h01`–`h24`):

| Display target | Historical/runtime identifier | Notes |
|---|---|---|
| US AQI | `us_aqi` | AQI provenance remains model-estimated |
| Temperature | `temperature_2m` | Continuous target |
| Precipitation | `precipitation` | Continuous target |
| Rain probability | `rain_flag` | Historical label is binary; runtime contract represents probability |
| Relative humidity | `relative_humidity_2m` | Bounded percentage |
| UV index | `uv_index` | Model-estimated source |
| Wind speed | `wind_speed_10m` | Continuous target |
| Wind direction | `wind_direction_10m` | Circular target represented through sine/cosine in model paths |

The target builder aligns each future value with the origin timestamp and verifies exact hourly offsets. This target contract describes implemented preparation and runtime interfaces; it does not mean that live forecast output is available.

## Feature engineering and leakage controls

The feature builder uses calendar features in Abbottabad local time, origin-time weather/AQ values, circular wind-direction features, and configured lag and rolling statistics. Its historical feature table contains 91 origin features. Horizon-conditioned modeling adds the numeric horizon and two cyclic target-hour features.

The feature timeline is constructed chronologically, and feature values are based on data at or before the forecast origin. Split origins are validated against the corresponding target files. A 168-hour training warm-up supports the longest lag/rolling context. Forecast input adaptation is separate and validates a 169-hour UTC input context.

Model development loads training and validation features/targets through a loader that does not read the held-out test files. Validation is used for model comparison. Test evaluation has a separate loading/evaluation path and is not part of routine model-selection loading. Phase 4 held-out results are intentionally not reproduced or reused in this documentation.

## Model families and metrics

Implemented experiment code includes baseline comparisons, scikit-learn Ridge and Logistic Regression variants, and HistGradientBoosting regression/classification variants. Rain uses probability outputs; wind direction uses circular transformations. The metric helpers support regression, probability, precipitation diagnostics, and circular direction measures.

No accuracy or performance numbers are claimed here. The presence of training or evaluation code does not establish model approval or operational forecast quality.

## Registry and approval

The local registry currently contains **22 candidate versions and 0 approved versions**; all current registry entries are candidates. The model resolver intentionally accepts approved models only and fails closed on candidate-only state. Forecasting is therefore unavailable by design. The dashboard provides historical analytics only and reads registry summary information without loading or promoting model artifacts.

The registry uses local JSON metadata and artifact records containing paths, component labels, file sizes, and SHA-256 digests. Model `.joblib` files are excluded from Git. The artifact manifest and hydration tooling can verify and restore files from a user-supplied local bundle or explicitly configured archive URL. Hydration is not model approval and is not required by the historical dashboard.

## Why live forecasting is unavailable

Genuine live forecasting remains unavailable because:

1. Compatibility and operational behavior of live weather and air-quality sources have not been verified or connected.
2. The registry has no approved model versions.
3. No production inference service or scheduled production forecast is enabled.
4. CAMS Global AQ and UV values are atmospheric model estimates and must not be presented as ground-station measurements.

The LangGraph flow is an injectable orchestration foundation. It can accept provider callables and validates forecasts, but the repository does not connect it to verified production data acquisition. No automatic model approval, promotion, or retraining occurs. The dashboard remains historical-only and does not load artifacts.
