# Development and Verification

[Back to the project README](../README.md) · [Architecture](ARCHITECTURE.md) · [Data and Models](DATA_AND_MODELS.md) · [Local Deployment](LOCAL_DEPLOYMENT.md)

## Repository setup

Use Python **3.12.10** in a project-local Windows virtual environment. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install optional dependency tiers only for the work being performed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-agent.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

`requirements-agent.txt` includes the base manifest plus LangGraph and the Groq SDK. `requirements-dashboard.txt` includes the agent manifest plus Streamlit.

## Dependency manifests

| Manifest | Purpose |
|---|---|
| `requirements.txt` | Pinned numerical, ingestion, model, registry, and test runtime dependencies |
| `requirements-agent.txt` | Optional LangGraph and Groq explanation dependencies |
| `requirements-dashboard.txt` | Streamlit dashboard dependencies layered over the agent/runtime manifest |
| `src/agentweather/dashboard/requirements.txt` | Streamlit Community Cloud entry-point manifest; eager imports require agent/runtime dependencies |
| `requirements-cloud.txt` | Alternate root manifest; its custom filename is not selected automatically by Community Cloud |

The tests use Python's standard-library `unittest`; no third-party test-only package is listed in the base manifest.

## Tests and checks

Run the suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the offline automation wrapper to perform dependency consistency and unit-test checks:

```powershell
.\.venv\Scripts\python.exe src\agentweather\automation.py
```

The wrapper invokes `pip check` followed by `unittest` discovery. `--dry-run` lists these steps without executing them. The existing suite covers historical ingestion validation, preprocessing, feature leakage controls, model contracts, registry resolution and integrity, agent graph behavior, monitoring, PSI drift, dashboard behavior, and automation.

The final-evaluation unit test exercises that code with synthetic split fixtures; it does not load the project's held-out dataset.

The GitHub Actions workflow is manually dispatched (`workflow_dispatch`) with read-only repository contents permission. It runs offline validation; it is not a scheduler for ingestion, model training, or production forecasts.

## Environment variables

These names are read by optional components. No secret values belong in source control or documentation.

| Name | Use |
|---|---|
| `GROQ_API_KEY` | Optional credential read by the injected Groq explanation client. Not needed by the historical dashboard; never print or commit its value. |
| `AGENTWEATHER_METRICS_FILE` | Optional path to a local forecast-metrics JSONL file for dashboard display. |
| `AGENTWEATHER_DRIFT_REPORT_FILE` | Optional path to an explicit local PSI drift-report JSON file for dashboard display. |
| `AGENTWEATHER_LOG_FILE` | Optional path for persistent structured logging. |
| `AGENTWEATHER_ARTIFACTS_URL` | Optional explicit archive URL used by artifact hydration tooling; hydration is a separate operation and does not approve models. |

The dashboard does not require credentials and makes no live weather, air-quality, or Groq calls.

## Data, artifacts, and logs

- Raw and processed historical data are local and excluded from Git.
- `.env` and `.streamlit/secrets.toml` are ignored; never add credentials or secret values to documentation, logs, or commits.
- Model `.joblib` artifacts and `logs/` are excluded from Git. Artifact manifests verify size and checksums; hydration is separate from registry approval.
- Do not commit generated data, logs, model artifacts, credentials, or held-out evaluation results.
- Keep train, validation, and Phase 4 held-out test roles distinct. The normal training/validation loader does not load test files; do not reuse held-out results for model selection or operational claims.

## Project constraints

- The registry currently has 22 candidate model versions and 0 approved versions.
- No production model inference, model promotion, automatic retraining, or scheduled production forecast is enabled.
- Live source compatibility remains unverified.
- CAMS Global AQ and UV values are atmospheric model estimates, not ground-station measurements.
- The Streamlit dashboard is read-only historical analytics. It does not load or promote model artifacts.
- PSI drift reporting requires explicitly supplied reference/comparison inputs and baseline provenance; it is not a model-performance or concept-drift claim.

For component boundaries and data flow, see [Architecture](ARCHITECTURE.md) and [Data and Models](DATA_AND_MODELS.md). For running the dashboard, see [Local Deployment](LOCAL_DEPLOYMENT.md).
