# Local Windows Deployment

[Back to the project README](../README.md) · [Architecture](ARCHITECTURE.md) · [Data and Models](DATA_AND_MODELS.md) · [Development](DEVELOPMENT.md)

## Scope

These instructions run the read-only historical analytics dashboard on Windows. They do not configure live weather/AQ providers, model inference, artifact loading or promotion, automatic retraining, or scheduled forecasts.

## Requirements and local assets

- Windows and Python **3.12.10**.
- The repository checkout and its `.venv` virtual environment.
- Dashboard dependencies from `requirements-dashboard.txt`.
- Historical CSV at either:
  `data\processed\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv` or
  `deployment_data\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv`

The original CSV is Git-ignored; the deployment copy is intentionally packageable for a public historical demonstration. The launcher checks for the interpreter and at least one CSV path. The dashboard uses the local `image-29-1-600x410.jpg` photograph as a background when present and falls back to a CSS weather background if the file is unavailable. Its redistribution rights are unverified; it remains Git-ignored and must not be included in a public deployment unless rights are confirmed. The launcher does not download data or install packages.

## Create the environment and install dependencies

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

Confirm the interpreter reports Python 3.12.10. The local dashboard manifest includes the project agent/runtime dependencies and Streamlit.

## Launch and stop

Run the root-level launcher:

```powershell
.\run_dashboard.bat
```

It switches to the project directory regardless of the caller's current directory, checks required files, and runs:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\agentweather\dashboard\app.py --server.address=127.0.0.1
```

The batch launcher binds the local demonstration to loopback (`127.0.0.1`). To launch manually from the project root, use the same command and address override. This setting is local to the Windows launcher/manual command; `.streamlit/config.toml` does not set a server address, so it does not constrain a future Streamlit Community Cloud runtime. The address override does not change static-file serving, CORS, or XSRF settings, and does not add authentication. To stop Streamlit, press **Ctrl+C** in the terminal running it. The batch launcher keeps its window open so startup errors remain visible.

## Offline validation

The local offline validation command runs `pip check` and the complete `unittest` discovery suite; it does not call weather APIs or run forecasts:

```powershell
.\.venv\Scripts\python.exe src\agentweather\automation.py
```

To display the planned checks without running them:

```powershell
.\.venv\Scripts\python.exe src\agentweather\automation.py --dry-run
```

The direct test-suite command is:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Troubleshooting

| Symptom | Check |
|---|---|
| Launcher says the interpreter is missing | Create `.venv` with `py -3.12 -m venv .venv`, then install the dashboard manifest |
| `No module named streamlit` or another dependency | Install `requirements-dashboard.txt` with the `.venv` interpreter; the launcher intentionally does not install/upgrade anything |
| Historical CSV is missing | Restore an authorized CSV at either supported path; the launcher does not fetch it |
| Dashboard reports historical data unavailable | Confirm that the CSV is the merged historical dataset with the expected schema, and that the dashboard dependencies are installed |
| Port is already in use | Stop the other local Streamlit process or choose an available port when launching manually |

## Deployment boundary

The local dashboard uses historical data, local registry summary metadata, and optional explicitly configured local monitoring files. It does not make live provider calls, run forecasting inference, load/promote model artifacts, or consult Phase 4 held-out evaluation reports.

## Streamlit Community Cloud configuration

For a public historical-only demonstration, use `src/agentweather/dashboard/app.py` as the app entry point and Python 3.12. Community Cloud searches the app entry-point directory before the repository root, so it will find [`src/agentweather/dashboard/requirements.txt`](../src/agentweather/dashboard/requirements.txt). This manifest retains LangGraph, Groq, and registry/model dependencies currently imported by eager package initializers, although the dashboard does not run forecasting or training. The root `requirements-cloud.txt` is not selected automatically. The Cloud build has not been tested.

The public CSV under `deployment_data` is bundled with the app. A public deployment exposes historical values to its viewers; it is not a private data store. Confirm applicable data rights and attribution before publishing.
