# AgentWeather
## Final Internship Project Report

### Historical Weather and Air-Quality Analytics with a 24-Hour Forecasting Research Foundation

## 1. Cover Page Information and Project Title

| Submission detail | Information |
|---|---|
| Institution | [University / Institution name] |
| Department | [Department name] |
| Program | [Degree / internship program] |
| Submitted by | [Student name] |
| Student ID | [Student ID] |
| Project supervisor | [Supervisor name] |
| Project location | Abbottabad, Pakistan |
| Report date | 31 December 2026 |

> **Implementation-status note:** This report describes the repository as inspected on the report date. It distinguishes existing code and validation foundations from future, unconnected production capabilities. It does not publish model-performance results or Phase 4 held-out evaluation results.

## 2. Abstract

AgentWeather is a research-oriented software project for historical weather and air-quality analysis and an intended 24-hour forecasting workflow for Abbottabad, Pakistan. The project collects historical series through Open-Meteo endpoints, validates and aligns UTC hourly data, prepares eight targets over 24 forecast horizons, and constructs causal origin-time features. It includes baseline and scikit-learn model experiments, a local model registry with an approved-only runtime resolver, a typed LangGraph orchestration foundation, structured logging, local forecast-run metrics, and reference-based Population Stability Index (PSI) distribution comparisons.

The current user-facing application is a read-only Streamlit dashboard over a local historical dataset of 29,880 hourly records from 2022-08-05 through 2025-12-31. Air-quality and UV values attributed to CAMS Global are atmospheric model estimates, not ground-station measurements. The registry contains 22 candidate versions and zero approved versions. Live source compatibility has not been verified, so the project does not provide production forecasting. The report summarizes implementation, test evidence, deployment boundaries, and future work without reproducing held-out evaluation results. [1–12]

## 3. Introduction

Weather and air-quality systems require dependable time-series data, clear provenance, reproducible preprocessing, and careful separation between model experimentation and operational use. AgentWeather brings these concerns together in a modular Python repository: historical collection, validation, feature engineering, model experimentation, artifact governance, agent orchestration, monitoring foundations, offline automation, and a local dashboard. [1–12]

The project has two distinct outcomes. First, it provides usable historical analytics through a local Streamlit interface. Second, it implements parts of a potential forecasting pipeline, including input and output contracts, model-resolution controls, and an explanation workflow. The latter is a research foundation: verified live providers and approved forecast models are not connected. [1–3, 7–10]

## 4. Problem Statement

The project addresses the engineering problem of building a reproducible, location-specific path from historical weather and air-quality records to a governed 24-hour forecast interface, while preserving source provenance and preventing unsupported claims about operational readiness.

Historical weather and atmospheric-model estimates can support retrospective analysis and model experimentation. However, a forecasting application additionally needs verified live inputs, compatible feature distributions, approved models, operational monitoring, and an accountable deployment path. In AgentWeather, those production prerequisites are not yet established. The current product boundary is therefore historical analytics rather than live prediction. [1–3]

## 5. Project Objectives

The project objectives are to:

1. Acquire hourly historical weather and air-quality data for Abbottabad from documented Open-Meteo endpoints.
2. Validate timestamps, schemas, completeness, numeric domains, and alignment before combining data.
3. Generate leakage-aware historical features and eight future target series for horizons `h01` through `h24`.
4. Compare baseline, linear, and tree-based forecasting experiments using controlled training and validation workflows.
5. Store model metadata and artifact integrity information in a local registry, with explicit approval required for runtime resolution.
6. Prototype a stateful, validated agent workflow with parallel weather and air-quality branches and a deterministic explanation fallback.
7. Add local structured logging, forecast-run metrics, and reference-based distribution-shift reporting.
8. Provide a read-only historical dashboard and manual offline dependency/test validation.

These objectives describe project scope; they do not imply that all components have been deployed as a production service. [1–12]

## 6. Scope and Boundaries

### In scope

- Historical weather, air-quality, and UV ingestion modules and data validation.
- Historical merge, rain-label creation, chronological target generation, and feature engineering.
- Offline baseline and machine-learning model experiment code.
- Local model metadata, artifact verification, approval gating, and runtime contracts.
- Injectable LangGraph nodes, forecast validation, deterministic explanation, and optional Groq client.
- Local event logging, metrics recording, PSI distribution comparison, and offline automation.
- A read-only Streamlit dashboard and a Windows launcher for that dashboard.

### Outside the current operational scope

- Verified live weather or air-quality provider adapters.
- Approved production forecast models or an active production inference service.
- Automatic model retraining, model promotion, or scheduled forecast generation.
- Production drift monitoring with an approved reference baseline.
- Cloud deployment, Docker packaging, authentication, and a managed model-serving environment.
- Claims of ground-station AQ/UV observations from CAMS Global values.
- Publication of Phase 4 held-out evaluation metrics in this report.

The dashboard does not call external data providers, run inference, or load/promote model artifacts. The separate Groq client can make a provider request when explicitly injected and configured, but it is not connected to the dashboard or a production forecast path. [2–5, 7–12]

## 7. Functional Requirements

| ID | Functional requirement | Current implementation status |
|---|---|---|
| FR-01 | Retrieve historical weather variables for the project location and period | Implemented through the Open-Meteo Archive ingestion module |
| FR-02 | Request historical pollutants, AQI, and UV estimates using the configured CAMS Global domain | Implemented through Open-Meteo Air Quality endpoints |
| FR-03 | Validate hourly timestamps, required fields, numeric values, and selected physical bounds | Implemented in source ingestion, merge, and forecast-input validators |
| FR-04 | Merge weather, AQ, and UV series by aligned UTC time and derive a rain label | Implemented; `rain_flag` uses a 0.1 mm precipitation threshold |
| FR-05 | Create eight target series across 24 future hourly horizons | Implemented in target preparation; this is not evidence of live output |
| FR-06 | Construct causal feature rows using information available at or before forecast origin | Implemented for historical and validated forecast-input paths |
| FR-07 | Train and compare baseline, linear, and tree model experiments | Experiment code is present; no scores are stated here |
| FR-08 | Resolve models only when explicitly approved and verify artifacts/schema | Implemented; current registry has no approved versions |
| FR-09 | Orchestrate weather/AQ forecast branches, validate outputs, and prepare explanations | Implemented as an injectable workflow foundation; live providers are not connected |
| FR-10 | Record structured events and optional forecast-run metrics | Implemented as local logging/metrics utilities |
| FR-11 | Compare explicit reference and comparison datasets for distribution shift | Implemented as PSI; no production baseline is available |
| FR-12 | Display historical charts and selected local status information | Implemented in the read-only Streamlit dashboard |
| FR-13 | Run dependency consistency and unit-test checks manually | Implemented in the offline CLI and manual GitHub Actions workflow |

## 8. Non-Functional Requirements

| Requirement | Design evidence and boundary |
|---|---|
| Data integrity | Validators enforce schema, hourly UTC continuity, required values, numeric bounds, and source alignment. |
| Leakage control | Features are based on data at or before `t0`; target generation and split handling use chronological origins and purge gaps. |
| Reproducibility | Direct dependencies are pinned in tiered requirement files; model experiments define a fixed random state. |
| Deterministic analysis | PSI uses reference-derived quantile cut points, explicit smoothing, ordered feature schemas, and serializable structured results. |
| Governance | Registry statuses distinguish candidate, approved, and archived versions; runtime resolution requires approval. |
| Fault visibility | Ingestion, automation, and runtime paths return or log controlled failure information rather than reporting false success. |
| Provenance | Forecast input metadata and CAMS caveats are represented explicitly in the forecast contract. |
| Privacy and secret handling | Structured logs use allow-listed fields; the optional Groq key is read from an environment variable and is not required by the dashboard. |
| Read-only user interface | The dashboard reads local data and metadata; it does not write/promote models or initiate forecasts. |
| Portability | The local dashboard has a Windows launcher; the offline workflow runs on a GitHub-hosted Linux runner. |
| Production readiness | Not met: live source compatibility is unverified and there are zero approved model versions. |

## 9. System Architecture

The system has a historical data path, an experimental model and registry path, a separate injectable runtime foundation, and local operational/dashboard components. A visible separation is intentional: the dashboard reads historical data and status; it is not connected to live forecast inference. [2]

```mermaid
flowchart LR
    subgraph Historical["Historical data and experiments"]
        WEATHER["Open-Meteo Archive<br/>weather history"]
        AIR["Open-Meteo Air Quality<br/>CAMS Global AQ and UV"]
        INGEST["Ingestion and validation"]
        BASE["UTC merged historical base"]
        PREP["Targets and causal features"]
        EXP["Baselines and scikit-learn experiments"]
        REG["Local registry<br/>22 candidates / 0 approved"]
        WEATHER --> INGEST
        AIR --> INGEST
        INGEST --> BASE
        BASE --> PREP
        PREP --> EXP
        EXP --> REG
    end

    subgraph Runtime["Forecasting foundation (not production-connected)"]
        LIVE["Verified live provider adapters<br/>not implemented"]
        INPUT["Validated 169-hour UTC input"]
        ADAPTER["Feature adapter<br/>24 rows x 94 features"]
        RESOLVER["Approved-only resolver"]
        GRAPH["LangGraph forecast workflow"]
        VALIDATE["Forecast output validation"]
        EXPLAIN["Deterministic explanation<br/>optional injected Groq provider"]
        RESPONSE["Structured response"]
        LIVE -. "unverified / unconnected" .-> INPUT
        INPUT --> ADAPTER
        REG --> RESOLVER
        ADAPTER --> GRAPH
        RESOLVER --> GRAPH
        GRAPH --> VALIDATE
        VALIDATE --> EXPLAIN
        EXPLAIN --> RESPONSE
    end

    subgraph LocalOps["Local operations"]
        LOGS["Structured logs and run metrics"]
        PSI["Explicit reference/comparison PSI"]
        AUTO["Manual offline validation"]
        WORKFLOW["GitHub Actions workflow_dispatch"]
        AUTO --> WORKFLOW
    end

    subgraph Dashboard["Read-only historical dashboard"]
        CSV["Local merged CSV"]
        META["Local registry summary"]
        UI["Six-section Streamlit UI"]
        CSV --> UI
        META --> UI
        LOGS -. "optional configured path" .-> UI
        PSI -. "explicit report path only" .-> UI
    end
```

### Architectural interpretation

- The historical data path is implemented and produces local files; the dashboard requires those files to be present.
- Model code and a registry resolver exist, but the registry's candidate-only state prevents approved runtime model resolution.
- The runtime path has strict input, feature, model, and output contracts. Provider acquisition remains injected/unconnected.
- The PSI detector is a standalone explicit-input analysis tool; it does not infer a production baseline from dashboard charts.
- Offline automation validates the environment and tests. It does not schedule data collection, training, or forecasts.

## 10. Data Ingestion and Preprocessing

### Historical sources

The weather ingestion module calls the Open-Meteo Archive endpoint for Abbottabad coordinates and requests hourly temperature, humidity, precipitation, rain, pressure, cloud cover, wind speed, wind direction, and gusts. The air-quality module requests PM2.5, PM10, and US AQI using the `cams_global` domain. A separate UV module requests `uv_index` and `uv_index_clear_sky` from that domain. All use UTC timestamps. [6, 13, 14]

The dataset window is **2022-08-05 through 2025-12-31**, with **29,880 hourly records**. The merged base schema has 15 columns: UTC time, weather variables, PM2.5, PM10, US AQI, UV index, clear-sky UV index, and `rain_flag`. The derived binary rain label is set when precipitation is at least 0.1 mm.

### Validation and merge

The source-specific validators check required columns, nonempty data, timestamp validity, uniqueness, hourly continuity, missing values, numeric types, and appropriate variable ranges. The merge process requires all three prepared source CSVs, validates record count and UTC continuity, checks timestamp alignment, and refuses to overwrite an existing output. Raw JSON and processed CSV outputs are local and excluded from Git. [6]

The target preparation layer constructs each future value at horizons `h01`–`h24` from a complete continuous UTC timeline, then slices the configured chronological origin splits. It validates target schema, completeness, and horizon alignment. The training/validation loader is separate from the held-out evaluation loader; the latter is not used in this report. [6, 7]

### Historical processing pipeline

```mermaid
flowchart LR
    W["Weather archive response"] --> WV["Weather schema and range checks"]
    A["CAMS AQ response"] --> AV["AQ schema and completeness checks"]
    U["CAMS UV response"] --> UVV["UV schema and completeness checks"]
    WV --> RAW["Raw JSON and processed source CSVs"]
    AV --> RAW
    UVV --> RAW
    RAW --> MERGE["UTC timestamp alignment and merge"]
    MERGE --> RAIN["Derive rain_flag from precipitation"]
    RAIN --> BASE["15-column merged historical base"]
    BASE --> TARGETS["Eight target series x 24 horizons"]
    BASE --> FEATURES["91 causal origin features"]
    TARGETS --> SPLITS["Chronological target splits"]
    FEATURES --> SPLITS
    SPLITS --> EXP["Training and validation experiments"]
```

No historical API request was made for this report. The API descriptions above reflect inspected source code and official endpoint documentation, not a fresh provider response. [6, 13, 14]

## 11. Exploratory Data Analysis

The repository's `notebooks/` directory contained no notebook files during inspection. No separate, verifiable exploratory-analysis notebook or EDA report was therefore available to support claims about correlations, distributions, seasonality findings, or pollutant episodes.

The Streamlit dashboard provides descriptive historical exploration through date-range filtering and charts/cards for temperature, precipitation, relative humidity, wind speed/direction, US AQI, PM2.5, PM10, and UV. It exposes the CAMS estimate disclaimer and does not infer causation or produce forecasts. This report does not add statistical findings not present in the inspected project evidence. [1, 10]

## 12. Feature Engineering

The historical feature builder creates **91 origin-time features** from calendar components, current-origin observations, circular wind-direction encodings, selected lags, rolling statistics, and derived interactions. Calendar features use the Abbottabad local timezone (`Asia/Karachi`), while stored origins remain UTC. Rolling windows include the current origin and use only values at or before `t0`, consistent with the implemented backtesting convention. [6]

The horizon-conditioned model schema contains 94 features: 91 origin features, a numeric horizon from 1 to 24, and local target-hour sine/cosine features. Forecast input adaptation requires an exact 169-hour UTC window ending at the forecast origin (168 hours of prior context plus `t0`) and validates the resulting 24-by-94 ordered feature matrix. The historical train split drops a 168-row warm-up associated with the longest feature lag. [6, 7]

Leakage safeguards include chronological target generation, split-origin alignment checks, finite-value validation, explicit context-window validation, and disjoint-origin checks in model workflows. These controls are intended to prevent future observations from entering origin features; they do not establish that the models are accurate. [6, 7, 12]

## 13. Forecasting Model Development

### Forecast contract

The intended forecast contains 24 hourly values for each of the following eight targets:

| Target | Internal name | Model treatment |
|---|---|---|
| US AQI | `us_aqi` | Regression target |
| Temperature | `temperature_2m` | Regression target |
| Precipitation | `precipitation` | Regression target |
| Rain probability | `rain_flag` | Binary historical label; runtime represents probability |
| Relative humidity | `relative_humidity_2m` | Regression target with physical range handling |
| UV index | `uv_index` | Regression target; source is a CAMS Global estimate |
| Wind speed | `wind_speed_10m` | Regression target |
| Wind direction | `wind_direction_10m` | Circular target, encoded/reconstructed with sine/cosine |

### Experiment families

The codebase includes persistence and seasonal-naive baselines, rain climatology baselines, Ridge regression, Logistic Regression for the binary rain target, and scikit-learn HistGradientBoosting regressors/classifiers. Some experiment specifications use log transforms for nonnegative targets; probability estimates are extracted from classifiers, and direction estimates are reconstructed from circular components. [7, 16]

Metrics are implemented for continuous regression (MAE, RMSE, and R²), probability estimates (Brier score, log loss, ROC-AUC, and PR-AUC), precipitation diagnostics, and circular wind-direction errors. These are metric definitions only. **This report intentionally gives no metric values, rankings, or accuracy claims.** [7]

Training and validation loading is designed not to read held-out test features/targets. A distinct one-time final-evaluation loader and evaluation path exist. The project’s held-out evaluation results are not reproduced here and must remain isolated from routine model selection. [3, 7]

## 14. Model Registry and Governance

The project uses a local JSON-backed registry with typed records for model name/version, target, family, lifecycle status, feature schema, training configuration, validation/test metric metadata, and artifact entries. Artifact records include a relative path, component, byte size, and SHA-256 digest. The local backend verifies artifact integrity; packaging/hydration utilities are separate from approval. [7]

The current registry contains **22 candidate versions and 0 approved versions**. A candidate is not usable as an approved production model. `RuntimeModelResolver` rejects candidate and archived records for inference and requires exactly one approved version for a target. The current dashboard reads registry metadata only; it does not deserialize or promote model artifacts. [1–3, 7]

Artifact files are excluded from Git. A local artifact manifest and hydration workflow can restore or verify artifacts when explicitly invoked, but hydration does not change model status. No candidate artifacts were loaded or promoted for this report.

## 15. LangGraph Agent Architecture

The agent uses a typed shared state containing run/location information, the UTC origin and 24 future timestamps, weather and air-quality forecast payloads, validation state, provenance caveats, explanation output, and trace information. The graph validates context, fans out to weather and air-quality branches, merges updates through reducers, validates the combined eight-by-24 output, and then routes to explanation or directly to the final response. [8, 17]

The parallel branches receive injected provider callables. The state and provider contracts include UTC timestamps and input provenance. The runtime provider pair can share inference across both branches, but acquisition of compatible live inputs is not implemented as a verified production adapter. With zero approved registry versions, runtime model resolution cannot yield an approved forecast model. [7, 8]

```mermaid
flowchart TD
    START["Start"] --> INIT["Initialize and validate context"]
    INIT -->|"Invalid context"| FINAL["Build structured response"]
    INIT -->|"Valid context"| WEATHER["Weather provider branch<br/>six targets"]
    INIT -->|"Valid context"| AIR["Air-quality provider branch<br/>US AQI and UV"]
    WEATHER --> VALIDATE["Validate all eight targets<br/>and 24 values each"]
    AIR --> VALIDATE
    VALIDATE -->|"Failed or incomplete"| FINAL
    VALIDATE -->|"Passed"| EXPLAIN["Explanation node"]
    EXPLAIN -->|"Provider success"| FINAL
    EXPLAIN -->|"No provider or provider failure"| DETERMINISTIC["Deterministic fallback logic<br/>inside explanation node"]
    DETERMINISTIC --> FINAL
    FINAL --> DONE["End"]
    LIVE["Verified live acquisition<br/>not connected"] -.-> WEATHER
    LIVE -.-> AIR
    GROQ["Optional injected Groq client"] -. "optional explanation call" .-> EXPLAIN
```

The diagram distinguishes the implemented graph topology from unimplemented live acquisition. The graph can be exercised with injected providers and test doubles; this does not mean a production forecast service is active. [8, 12]

## 16. AI Explanation Layer

When forecast arrays pass validation, the deterministic explanation function summarizes the supplied values and retains the CAMS Global provenance caveat. The explanation is generated from validated state and does not act as a numerical forecaster. [8]

An optional `GroqExplanationClient` implements the explanation-provider interface and reads `GROQ_API_KEY` from the process environment unless a key is supplied explicitly to the client. The prompt tells the provider to explain only the supplied forecasts, not to invent or modify numerical values, and not to describe CAMS estimates as station measurements. A missing provider or controlled provider failure selects the deterministic fallback. [8, 18]

The Groq client is not invoked by the historical dashboard, and no Groq request was made for this report. The optional client’s existence does not imply live forecasting or production AI deployment.

## 17. Logging, Monitoring, and Drift Detection

### Structured logging and run metrics

The structured logger emits JSON events with an allow-listed set of fields such as UTC timestamp, severity, event/component identifiers, safe run ID, outcome, and duration. It does not serialize arbitrary log messages. Optional file logging is local. The forecast metrics recorder distinguishes `synthetic` and `production` execution kinds, records outcomes and selected failure categories, and can persist JSON Lines. Its schema supports those categories; that does not establish that production runs have occurred. [9]

### PSI distribution-shift foundation

The drift detector requires explicit reference and comparison DataFrames with identical ordered schemas, real finite numeric values, and explicit `ReferenceMetadata`. It derives quantile cut points from the reference set, smooths bin shares to handle empty bins, and has defined handling for constant reference features. It returns per-feature PSI results and an overall summary with configurable thresholds. Synthetic baselines must be labeled synthetic; the only supported baseline kinds are synthetic and unapproved. [9]

PSI indicates distribution shift only. It does not prove concept drift, prediction-performance drift, or model degradation. The project has no approved production reference baseline, and the dashboard displays a drift report only when an explicit local report path is configured. It does not calculate PSI from historical charts. [2, 3, 9]

### Dashboard and monitoring architecture

```mermaid
flowchart LR
    CSV["Local merged historical CSV"] --> LOAD["Schema and timestamp validation"]
    LOAD --> FILTER["UTC date-range filtering"]
    FILTER --> UI["Historical dashboard pages and charts"]
    REG["Local registry JSON metadata"] --> STATUS["Read-only status summary"]
    STATUS --> UI
    LOG["Structured local logs"] -. "status only / configured path" .-> MON["Monitoring page"]
    METRICS["Optional forecast metrics JSONL"] --> MON
    DRIFT["Optional PSI report JSON"] --> CHECK["Report schema and provenance validation"]
    CHECK --> MON
    MON --> UI
    NOTE["No dashboard inference<br/>No automatic PSI calculation"] -.-> UI
```

The dashboard can display separately configured logs/metrics/drift information, but it does not generate forecasts, load models, or perform automatic drift detection. [10]

## 18. Offline Automation

The offline automation CLI runs two checks using the configured Python interpreter: `python -m pip check` followed by `python -m unittest discover -s tests -v`. It supports a dry run, structured run summaries, optional logs, and a lock to avoid overlapping executions. It does not run ingestion, training, or forecast scheduling. [5, 11]

The GitHub Actions workflow is configured with `workflow_dispatch`, read-only contents permission, and Python 3.12.10. It installs the dashboard requirements and runs the offline automation command. This is manual validation, not a production scheduler or forecast pipeline. [11, 21]

## 19. Streamlit Dashboard

The dashboard is a read-only historical application with six sections: Overview, Weather Analytics, Air Quality, Forecast Architecture, Monitoring, and System Status. It validates the merged CSV, filters chart data by UTC date, and displays historical measures and explicit status information. The dashboard uses the local `image-29-1-600x410.jpg` photograph as a background when present and falls back to a CSS weather-themed background if the file is unavailable. Visible Open-Meteo/Copernicus attribution and the CAMS model-estimate disclaimer are retained. The photograph's redistribution rights are unverified; it is Git-ignored and must not be included in public deployment unless rights are confirmed. [1–4, 10]

The System Status section separates historical data availability, registry state, offline automation, and production readiness. It reports 22 candidates and zero approved versions, explains that live forecasting requires verified live inputs and approved models, and states that the dashboard does not load/promote model artifacts. [1, 10]

### Local Windows launch

The Windows package requires Python 3.12.10, a project `.venv`, `requirements-dashboard.txt`, and a merged historical CSV at either the original processed path or the packaged `deployment_data` fallback. The root `run_dashboard.bat` checks these paths, binds the local dashboard to `127.0.0.1`, and runs Streamlit; it does not install dependencies or start a forecasting process. A manual launch command is documented in [Local Deployment](../docs/LOCAL_DEPLOYMENT.md). [4]

The deployment target is a local historical analytics dashboard. No Docker or cloud deployment is configured by this project package.

## 20. Technologies and Tools

| Technology | Project use | Manifest or documentation evidence |
|---|---|---|
| Python 3.12.10 | Application, data pipeline, tests, and automation | Project manifests and GitHub workflow |
| Requests | Historical endpoint requests and explicit artifact hydration tooling | `requirements.txt` |
| NumPy and pandas | Numeric arrays, tabular data, time handling, validation, and chart preparation | `requirements.txt`; project source |
| SciPy | Pinned numerical-runtime dependency | `requirements.txt` |
| scikit-learn | Ridge, Logistic Regression, HistGradientBoosting, and metric utilities | `requirements.txt`; model modules |
| joblib | Model artifact serialization/loading support | `requirements.txt`; registry/runtime modules |
| LangGraph | StateGraph orchestration and routing | `requirements-agent.txt`; agent graph |
| Groq Python SDK | Optional external explanation-provider client | `requirements-agent.txt`; Groq client |
| Streamlit | Historical dashboard, charts, and navigation | `requirements-dashboard.txt` |
| Python `unittest` | Standard-library test suite | Test modules and offline automation |
| GitHub Actions | Manual offline validation workflow | `.github/workflows/offline-validation.yml` |
| Mermaid | Source-controlled architecture diagrams in Markdown | Mermaid flowchart documentation |

The dependency manifests are tiered: `requirements.txt` defines the base runtime, `requirements-agent.txt` extends it with LangGraph and Groq, and `requirements-dashboard.txt` extends the agent tier with Streamlit. Exact pins are maintained in the manifests rather than duplicated here. [4, 5, 11, 15–22]

## 21. Testing and Verification Evidence

### Test organization

The inspected checkout contains 24 `test_*.py` modules and 201 `unittest` test methods. Coverage includes:

- Historical forecast-input schema, timestamps, numeric constraints, source metadata, and provenance.
- Feature leakage rules, forecast feature adaptation, and ordered horizon expansion.
- Baselines, linear/tree estimator behavior, registry schema, artifact import/packaging/integrity, and approved-only resolution.
- Runtime forecast shapes, physical bounds, timestamps, feature schema, and candidate-only failure behavior.
- LangGraph parallel execution, invalid-input routing, validation, provenance, and explanation fallback.
- Structured logging, forecast metrics, PSI edge cases and provenance, dashboard helpers/status, and offline automation.

The final-evaluation unit tests use synthetic in-memory split fixtures; no Phase 4 held-out result is reproduced here. [5, 12]

### Phase 10E verification results

The Phase 10E audit executed the following checks on the historical dashboard and its offline validation suite:

| Check | Phase 10E result | Scope |
|---|---|---|
| Complete `unittest` suite | 201 passed | Offline tests; final-evaluation tests use synthetic split fixtures |
| Focused dashboard tests | 14 passed | Dashboard data, status, and Forecasting UI |
| Streamlit AppTest | All six dashboard sections passed | Overview, Weather analytics, Air Quality, Forecasting, Monitoring, and System Status |
| `pip check` | Passed; no broken requirements found | Installed project environment |
| `git diff --check` | Passed | Tracked changes present during the Phase 10E audit |

These are software-validation results, not forecast-performance metrics or evidence of production readiness. No Phase 4 held-out results are presented.

## 22. Deployment Approach

### Supported current approach: local Windows dashboard

The verified packaged deployment is a local Windows Streamlit dashboard. The operator creates a Python 3.12.10 virtual environment, installs `requirements-dashboard.txt`, supplies a supported historical CSV, then starts `run_dashboard.bat`. The launcher validates the local prerequisites and launches Streamlit with the project environment. A separate minimal `requirements-cloud.txt` is prepared for a future Community Cloud deployment; the public deployment has not been performed. [4]

This deployment serves historical analytics only. No live weather/AQ source configuration, model artifact hydration, model promotion, inference, scheduled forecast, authentication, or cloud resource provisioning is part of the launcher.

### Validation workflow

The offline validation command is run explicitly by an operator or via manual GitHub Actions dispatch. It checks dependency consistency and unit tests; it does not schedule or execute forecasting. [5, 11, 21]

## 23. Known Limitations

1. **No production forecasting:** live source compatibility is unverified and the registry has zero approved model versions.
2. **Historical-only UI:** the dashboard reads a local CSV and local metadata; it does not run inference or make live provider calls.
3. **CAMS provenance:** AQ and UV values are atmospheric model estimates, not local ground-station readings.
4. **No production baseline:** PSI reports require explicit reference/comparison inputs; no approved production reference baseline is available.
5. **No concept-drift or model-quality inference:** PSI alone cannot establish prediction degradation, concept drift, or performance deterioration.
6. **EDA artifacts are absent:** no EDA notebook files were found in the inspected `notebooks/` directory, so no numerical EDA findings are claimed.
7. **Local data/artifacts:** required historical CSVs and model artifacts are not guaranteed in a fresh clone; the dashboard requires its local CSV and image.
8. **No automated lifecycle:** automatic retraining, model promotion, and scheduled production forecasts are inactive.
9. **No cloud deployment package:** the current deployment package addresses local Windows use only.
10. **Optional explanation dependency:** the Groq client requires an explicit provider configuration and credential; it is not required by the historical dashboard.

## 24. Future Improvements

Potential future work, subject to separate review and approval, includes:

- Conduct source-by-source live compatibility testing for timestamp conventions, units, historical/live feature equivalence, freshness, and location coverage before connecting a provider.
- Establish explicit model approval criteria and a controlled approval workflow; do not infer approval from candidate status.
- Add complete, reproducible exploratory analysis with documented provenance and without reusing held-out evaluation results for selection.
- Validate model behavior on permissible development data and preserve the designated held-out evaluation boundary.
- Establish a justified operational reference dataset and monitoring thresholds before interpreting PSI in production.
- Build an authenticated, observable, and resilient service/deployment architecture only after data and model readiness gates are satisfied.
- Add deployment-specific secret management and operational runbooks for any later cloud-hosted service.
- Expand ground-truth comparisons where appropriate, particularly for variables currently represented by atmospheric model estimates.

These items are proposals, not implemented capabilities or commitments to deploy production forecasting.

## 25. Conclusion

AgentWeather combines a historical data workflow, leakage-aware forecasting research components, a local governed model registry, an injectable LangGraph foundation, monitoring utilities, manual offline validation, and a read-only historical dashboard. The project demonstrates separation of data provenance, validation, candidate governance, and user-facing analytics.

The current deliverable is a local historical analytics application supported by a broader research codebase. The repository does not currently have verified live inputs or approved models, and therefore does not offer operational forecasts. Keeping these limits explicit is essential to interpreting the project accurately and defining responsible next steps.

## 26. References

### Project sources and documentation

1. AgentWeather project overview, phase status, targets, and local usage: [README.md](../README.md).
2. System architecture and component boundaries: [ARCHITECTURE.md](../docs/ARCHITECTURE.md).
3. Historical provenance, feature/model contracts, and registry status: [DATA_AND_MODELS.md](../docs/DATA_AND_MODELS.md).
4. Windows launcher and local deployment requirements: [LOCAL_DEPLOYMENT.md](../docs/LOCAL_DEPLOYMENT.md), [run_dashboard.bat](../run_dashboard.bat), and [requirements-dashboard.txt](../requirements-dashboard.txt).
5. Dependency tiers and offline validation: [DEVELOPMENT.md](../docs/DEVELOPMENT.md), [requirements.txt](../requirements.txt), [requirements-agent.txt](../requirements-agent.txt), and [automation.py](../src/agentweather/automation.py).
6. Historical ingestion, merge, target preparation, and feature engineering: [ingestion modules](../src/agentweather/ingestion/), [merge_historical_data.py](../src/agentweather/preprocessing/merge_historical_data.py), [prepare_forecasting_targets.py](../src/agentweather/preprocessing/prepare_forecasting_targets.py), and [build_features.py](../src/agentweather/features/build_features.py).
7. Model experiments, data loading, runtime inference, and local registry: [models](../src/agentweather/models/), [registry](../src/agentweather/registry/), [data_loader.py](../src/agentweather/models/data_loader.py), [resolver.py](../src/agentweather/registry/resolver.py), and [schema.py](../src/agentweather/registry/schema.py). Held-out report contents are intentionally not cited.
8. LangGraph state, graph, nodes, runtime provider, and optional Groq client: [agent package](../src/agentweather/agent/).
9. Structured logging, run metrics, and PSI implementation: [structured_logging.py](../src/agentweather/structured_logging.py), [monitoring_metrics.py](../src/agentweather/monitoring_metrics.py), and [drift_detection.py](../src/agentweather/drift_detection.py).
10. Dashboard application and helpers: [dashboard package](../src/agentweather/dashboard/).
11. Manual validation workflow: [offline-validation.yml](../.github/workflows/offline-validation.yml).
12. Existing unit tests: [tests/](../tests/). Earlier recorded outcomes are summarized in Section 21; no held-out result values are cited.

### Official technology documentation

13. Open-Meteo, “Historical Weather API.” https://open-meteo.com/en/docs/historical-weather-api (accessed 2026-12-31).
14. Open-Meteo, “Air Quality API.” https://open-meteo.com/en/docs/air-quality-api (accessed 2026-12-31).
15. pandas, “pandas documentation.” https://pandas.pydata.org/docs/ (accessed 2026-12-31).
16. scikit-learn, “User Guide.” https://scikit-learn.org/stable/user_guide.html (accessed 2026-12-31).
17. LangChain, “LangGraph overview.” https://docs.langchain.com/oss/python/langgraph/overview (accessed 2026-12-31).
18. Groq, “Quickstart.” https://console.groq.com/docs/quickstart (accessed 2026-12-31).
19. Streamlit, “Streamlit documentation.” https://docs.streamlit.io/ (accessed 2026-12-31).
20. Python Software Foundation, “`unittest` — Unit testing framework.” https://docs.python.org/3.12/library/unittest.html (accessed 2026-12-31).
21. GitHub, “Manually running a workflow.” https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow (accessed 2026-12-31).
22. Mermaid, “Flowcharts.” https://mermaid.js.org/syntax/flowchart.html (accessed 2026-12-31).
