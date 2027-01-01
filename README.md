# AgentWeather

AgentWeather is a research project for historical weather and air-quality analysis and an intended 24-hour forecasting workflow for Abbottabad, Pakistan. Its current user-facing application is a read-only Streamlit dashboard over local historical data. Forecasting components and an agent orchestration foundation exist in the repository, but live forecasting is not enabled.

## Problem and objectives

Local weather and air-quality decisions depend on timely, consistent information. AgentWeather explores a reproducible path from historical data collection and validation to features, forecasting experiments, model governance, and a future explainable forecast workflow.

Project objectives:

- Collect and validate hourly historical weather and air-quality series.
- Build aligned targets and leakage-aware features for a 24-hour horizon.
- Compare simple baselines and scikit-learn model families using isolated training and validation data.
- Keep model artifacts and registry status under explicit local governance.
- Prototype an injectable, validated forecast-agent graph with a deterministic explanation fallback.
- Provide historical analytics and offline validation without implying production forecasting.

## Current status

| Area | Implemented | Boundary |
|---|---|---|
| Historical data | Open-Meteo historical ingestion, validation, and merged datasets | Local inputs are required; current dashboard makes no provider calls |
| Features and targets | UTC hourly target construction and causal feature engineering | Prepared datasets are local project data |
| Model experiments | Baselines, linear models, tree models, and validation/evaluation code | Candidate experiments are not approved production models |
| Registry and runtime | Local metadata, artifact integrity checks, and approved-only resolution | 22 candidate versions; 0 approved versions |
| Agent workflow | LangGraph graph, input/output validation, provider interfaces, and deterministic explanation | No verified live source adapters or production inference |
| Monitoring | Structured logs, run metrics, and reference-based PSI reporting | No approved production drift baseline; PSI is not model-performance monitoring |
| Dashboard | Six-section, read-only historical Streamlit application | Historical analytics only; does not load or promote model artifacts |
| Automation | Offline `pip check` and unit tests via manual workflow dispatch | Not a production forecast scheduler |
| Local packaging | Windows `run_dashboard.bat` launcher | Packages only the historical dashboard |

Phase work represented in the repository spans project setup, Phases 1–9, and the Phase 10 deployment/documentation work. For component boundaries and implementation detail, see [Architecture](docs/ARCHITECTURE.md), [Data and Models](docs/DATA_AND_MODELS.md), [Local Deployment](docs/LOCAL_DEPLOYMENT.md), and [Development](docs/DEVELOPMENT.md).

### Phase implementation map

| Phase | Scope | Current repository status |
|---|---|---|
| 0 | Project foundation | Repository and Python project structure are present |
| 1 | Historical ingestion | Historical Open-Meteo ingestion and validation modules are implemented |
| 2 | Preprocessing and analysis | Historical preprocessing and target preparation are implemented |
| 3 | Feature engineering | Causal origin features and forecast input adaptation are implemented |
| 4 | Forecast model experiments | Baselines, linear/tree experiments, and isolated evaluation code are present; no performance results are claimed here |
| 5 | Registry and runtime | Local registry and approved-only resolution are implemented; current registry has no approved versions |
| 6 | Agent workflow | Injectable LangGraph foundation and deterministic explanation path are implemented; no verified live providers are connected |
| 7 | Monitoring and drift | Local metrics/logging and reference-based PSI foundation are implemented; no approved production baseline exists |
| 8 | Offline automation | Manual-only dependency and unit-test validation is implemented |
| 9 | Dashboard | Read-only historical Streamlit analytics are implemented |
| 10 | Deployment and documentation | Windows local dashboard launcher and project documentation are present; no cloud or production deployment is enabled |

This map describes repository implementation, not a production release or model approval.

## Forecasting scope

The intended forecast contract covers 24 hourly horizons (`h01` through `h24`) for eight targets:

| Target | Internal target name |
|---|---|
| US AQI | `us_aqi` |
| Temperature | `temperature_2m` |
| Precipitation | `precipitation` |
| Rain probability | `rain_flag` (binary historical label; runtime output is probability) |
| Relative humidity | `relative_humidity_2m` |
| UV index | `uv_index` |
| Wind speed | `wind_speed_10m` |
| Wind direction | `wind_direction_10m` |

This is the research and runtime contract, not a claim that live forecasts are available. Live forecasting requires verified live data sources and approved models; neither is currently in place.

## Historical data and provenance

The merged Abbottabad historical dataset contains 29,880 hourly records from **2022-08-05 through 2025-12-31**, timestamped in UTC. Weather history comes from the Open-Meteo Archive and has been processed and combined. Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Air-quality and UV values were obtained through the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) using CAMS Global atmospheric model estimates; they are **not ground-station measurements**. The dataset contains modified [Copernicus Atmosphere Monitoring Service](https://atmosphere.copernicus.eu/) Information 2022–2025. Neither the European Commission nor ECMWF is responsible for any use that may be made of the information. No redistribution permission is asserted here for the air-quality or UV values.

The original processed merged CSV remains local and Git-ignored. A byte-identical public demonstration copy is packaged at `deployment_data\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv`; both files contain historical values and should be treated as public if deployed publicly. The dashboard prefers the original local file and falls back to the deployment copy:

```text
data\processed\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv
```

See [Data and Models](docs/DATA_AND_MODELS.md) for dataset provenance, target construction, split boundaries, and artifact governance.

## Architecture

```text
Open-Meteo historical sources
        |
        v
Ingestion and validation -> aligned historical base -> 24-hour targets and causal features
                                                      |
                                                      v
                              training/validation experiments -> local candidate registry
                                                                |
                                                                v
                              approved-only runtime resolver -> injected agent graph

Local historical CSV + local registry summary -> read-only Streamlit dashboard
Explicit reference/comparison datasets -> PSI report (no production baseline)
Manual GitHub Actions dispatch -> pip check + unit tests
```

The architecture is implemented as modular research and validation components, not as a connected production service. Detailed flow and boundaries are documented in [Architecture](docs/ARCHITECTURE.md).

## Technologies and dependencies

The pinned dependency manifests include:

- Python 3.12.10
- Requests, NumPy, pandas, SciPy, scikit-learn, and joblib
- LangGraph and the Groq Python SDK for the optional agent/explanation layer
- Streamlit for the historical dashboard
- Python `unittest` and GitHub Actions for offline validation

Dependencies are separated by use: [`requirements.txt`](requirements.txt) for the numerical/runtime foundation, [`requirements-agent.txt`](requirements-agent.txt) for agent dependencies, [`requirements-dashboard.txt`](requirements-dashboard.txt) for the local dashboard environment, and [`src/agentweather/dashboard/requirements.txt`](src/agentweather/dashboard/requirements.txt) for Streamlit Community Cloud. Community Cloud searches the app entry-point directory before the repository root, so this entry-point-local `requirements.txt` is selected for `src/agentweather/dashboard/app.py`. It retains agent/registry dependencies currently reached through eager package imports; it does not imply that forecasting runs. The root [`requirements-cloud.txt`](requirements-cloud.txt) is not the recognized filename and is not selected by default. A Cloud build has not been run.

## Windows local dashboard

This deploys **historical analytics only**. It does not call live weather or air-quality providers, run model inference, load or promote model artifacts, or produce forecasts.

1. Install Python 3.12.10.
2. From the project root, create the environment if needed:

   ```powershell
   py -3.12 -m venv .venv
   ```

3. Install dashboard dependencies:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
   ```

4. Provide the original local historical CSV or the packaged `deployment_data` CSV. The dashboard uses the local `image-29-1-600x410.jpg` photograph as a background when present; if it is unavailable, a CSS weather-themed fallback is used. The photograph's redistribution rights are unverified, so it remains Git-ignored and must not be included in a public deployment unless its rights are confirmed.
5. Launch `run_dashboard.bat` from File Explorer or a terminal. To stop Streamlit, press **Ctrl+C** in its terminal window.

The launcher checks the virtual-environment interpreter and that a supported historical CSV is present, and binds the dashboard to `127.0.0.1` for local access only. It does not install packages or download data. The loopback setting is confined to this Windows launcher; it is not set in the shared Streamlit app configuration. See [Local Deployment](docs/LOCAL_DEPLOYMENT.md) for manual launch and troubleshooting instructions.

## Offline validation

The offline automation checks installed dependency consistency and runs the existing unit-test suite. From the project root:

```powershell
.\.venv\Scripts\python.exe src\agentweather\automation.py
```

Use `--dry-run` to list the checks without executing them. The automation and manual-only workflow do not call weather APIs, run model training, use the held-out evaluation set, or schedule forecasts.

Run tests directly with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite covers ingestion and validation, feature leakage constraints, model/runtime contracts, registry governance, agent behavior, monitoring, drift detection, dashboard presentation, and automation. The final-evaluation unit test uses synthetic split fixtures rather than the project's held-out dataset. See [Development](docs/DEVELOPMENT.md) for more details.

## Repository structure

```text
src/agentweather/
  ingestion/       Historical and forecast-input validation interfaces
  preprocessing/  Historical merge and target preparation
  features/       Causal historical features and forecast input adaptation
  models/          Baselines, scikit-learn experiments, metrics, and runtime
  registry/        Local registry, approved-only resolution, and artifact tools
  agent/           LangGraph state, nodes, validation, and explanations
  dashboard/       Read-only Streamlit application and data/status helpers
  automation.py    Offline dependency and test validation
tests/             Standard-library unittest suite
docs/              Architecture, data/model, deployment, and development guides
data/              Local raw/processed inputs; excluded from Git
models/             Local registry metadata and ignored model artifacts
run_dashboard.bat   Windows historical-dashboard launcher
```

## Model registry and governance

The local registry currently contains **22 candidate versions and 0 approved versions**. The model resolver intentionally accepts approved models only and rejects candidate-only state. Because every current registry entry is a candidate, live forecasting is unavailable by design. The dashboard provides historical analytics only; it reports registry status but does not load or promote model artifacts. Artifact hydration and integrity verification are separate operations and do not approve a model.

Training/model selection use training and validation data. The held-out Phase 4 evaluation data and results remain isolated and are not reproduced in this documentation. No automatic model approval, promotion, or retraining occurs.

## Known limitations and future work

- Verify the compatibility and quality of candidate live weather and air-quality sources before connecting any runtime providers.
- Establish explicit model approval governance and an approved model set before considering live inference.
- Obtain appropriate production reference data before interpreting PSI as an operational distribution-monitoring signal. PSI alone does not establish concept drift or model degradation.
- Keep CAMS Global AQ and UV values labeled as atmospheric model estimates.
- Treat the current dashboard as historical analytics, not as a production forecasting service.

No model-accuracy figures are stated here. No dashboard screenshot section is included because a verified dashboard screenshot asset was not identified in the repository.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Data and Models](docs/DATA_AND_MODELS.md)
- [Local Deployment](docs/LOCAL_DEPLOYMENT.md)
- [Development](docs/DEVELOPMENT.md)
