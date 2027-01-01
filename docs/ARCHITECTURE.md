# AgentWeather Architecture

[Back to the project README](../README.md) · [Data and Models](DATA_AND_MODELS.md) · [Local Deployment](LOCAL_DEPLOYMENT.md) · [Development](DEVELOPMENT.md)

## Overview

AgentWeather is organized as a historical data and model-research pipeline, a separately injectable forecast-agent foundation, local monitoring utilities, and a read-only Streamlit dashboard. These components are implemented in the repository, but they are not assembled into a production forecasting service.

```mermaid
flowchart LR
    subgraph Historical["Historical data and model development"]
        W["Open-Meteo Archive<br/>historical weather"]
        A["Open-Meteo Air Quality<br/>CAMS Global estimates"]
        I["Historical ingestion<br/>validation and merge"]
        B["UTC merged base<br/>15-column schema"]
        T["h01-h24 target construction"]
        F["Causal features<br/>origin-time inputs"]
        E["Baselines, linear and<br/>tree experiments"]
        R["Local registry<br/>22 candidates / 0 approved"]
        W --> I
        A --> I
        I --> B
        B --> T
        B --> F
        T --> E
        F --> E
        E --> R
    end

    subgraph Runtime["Forecast runtime foundation"]
        X["Validated forecast input<br/>169-hour UTC context"]
        FA["Forecast feature adapter"]
        MR["Approved-only model resolver"]
        G["LangGraph orchestration"]
        P["Injected weather and<br/>air-quality provider interfaces"]
        LIVE["Verified live source adapters<br/>not implemented"]
        V["Forecast output validation"]
        D["Deterministic explanation"]
        LLM["Optional Groq explanation"]
        RESP["Structured response"]
        X --> FA
        R --> MR
        FA --> P
        MR --> P
        G --> P
        P --> V
        V --> D
        D --> RESP
        V -. "optional provider" .-> LLM
        LLM -. "validated forecast text only" .-> RESP
    end

    subgraph Ops["Local operations"]
        LOG["Structured logs and<br/>forecast run metrics"]
        PSI["Explicit reference/comparison<br/>PSI report"]
        AUTO["Manual offline validation<br/>pip check + unittest"]
        GH["GitHub Actions<br/>workflow_dispatch"]
        AUTO --> GH
    end

    subgraph UI["Read-only dashboard"]
        CSV["Local merged historical CSV"]
        META["Local registry summary"]
        DASH["Six-section Streamlit UI"]
        CSV --> DASH
        META --> DASH
        LOG -. "optional configured files" .-> DASH
        PSI -. "explicit report path only" .-> DASH
    end

    LIVE -. "not connected" .-> P
```

The dashed line is an explicit boundary: provider interfaces can be injected, but the project has not verified or connected production live data sources. With no approved registry versions, the approved-only resolver cannot provide production models.

## Historical ingestion and preprocessing

Historical ingestion modules request weather and air-quality series from Open-Meteo historical endpoints. The pipeline validates timestamps and expected fields, aligns the series on continuous UTC hourly timestamps, derives the binary rain label, and writes processed outputs only after its overwrite checks pass. The merge implementation is in [`merge_historical_data.py`](../src/agentweather/preprocessing/merge_historical_data.py); the feature builder declares its required base input columns in [`build_features.py`](../src/agentweather/features/build_features.py).

Weather history and CAMS Global air-quality/UV values have different provenance. The latter are atmospheric model estimates, not ground-station observations. See [Data and Models](DATA_AND_MODELS.md) for the source and split details.

## Targets and feature engineering

The target builder constructs eight target series over horizons `h01` through `h24` from the complete hourly timeline, then validates and slices the configured splits. Feature engineering builds time-of-day/calendar, current-origin, lag, rolling-window, and related features using information available at or before the forecast origin. It checks feature values and origin-time alignment before export.

The historical feature table contains 91 origin features plus `origin_time`. The horizon-conditioned modeling representation adds the horizon and two local target-hour cyclic features. Forecast inputs use a separate adapter and validation contract; they are not obtained from a production provider in the current application.

## Forecasting model development

The repository includes simple baseline experiments, scikit-learn linear models (including Ridge and Logistic Regression), and HistGradientBoosting regressors/classifiers. Specialized handling covers probability output for the rain label and circular encoding/reconstruction for wind direction. Experiments fit on training data and use validation for model comparison.

The train/validation loader intentionally excludes the held-out test files. A separate final-evaluation loader and evaluation path exist for the designated Phase 4 test split; those held-out results are not presented in these documents. Model families, target definitions, and the evaluation boundary are described in [Data and Models](DATA_AND_MODELS.md).

## Registry and artifact resolution

The registry is a local JSON-backed filesystem implementation. Records include model/version metadata and artifact integrity information; artifact helpers verify file size and SHA-256. The runtime resolver accepts approved registry versions only. Current state is **22 candidate versions and 0 approved versions**.

Artifact packaging and hydration are separate from approval. Hydration restores or checks local files against a manifest; it does not change model status. The dashboard displays registry metadata and explicitly does not load or promote artifacts.

## LangGraph agent flow and explanations

The graph in [`graph.py`](../src/agentweather/agent/graph.py) receives weather and air-quality provider callables through dependency injection. It validates the forecast context, fans out to weather and air-quality forecast nodes, validates the combined output, and assembles a structured response. Invalid context or invalid forecasts do not proceed through the normal explanation path.

The explanation node has a deterministic fallback. An optional Groq explanation provider can be injected, but it is not a live forecast source and must not alter validated numerical predictions. The graph has no verified live provider connection or production entry point.

## Logging, metrics, and drift

- Structured logging emits controlled event fields to the configured console/file sinks.
- Forecast run metrics record run kinds, outcomes, and timing for the application path when a recorder is supplied.
- The Phase 7C PSI detector compares explicitly supplied reference and comparison datasets and requires baseline provenance metadata. Synthetic baselines are marked synthetic. It reports distribution differences only; it does not establish concept drift, forecast quality, or model performance.
- The dashboard can display explicitly configured local metrics and drift reports. It does not derive PSI from dashboard charts or infer drift without a supplied report.

There is no approved production reference baseline or production drift-monitoring connection.

## Offline automation

[`automation.py`](../src/agentweather/automation.py) runs `pip check` and Python's `unittest` discovery. The GitHub Actions workflow is manually triggered with `workflow_dispatch` and read-only contents permission. It validates the repository; it is not a scheduled ingestion or forecasting workflow.

## Streamlit dashboard

The dashboard in [`app.py`](../src/agentweather/dashboard/app.py) contains six sections: Overview, Weather Analytics, Air Quality, Forecast Architecture, Monitoring, and System Status. It reads the local merged historical CSV, local registry metadata, and optional explicitly configured monitoring files. The Overview additionally uses the project-root image asset.

The dashboard is read-only historical analytics. It does not call live providers, run inference, access held-out evaluation reports, load/promote model artifacts, or schedule forecasts. For setup details, see [Local Deployment](LOCAL_DEPLOYMENT.md).
