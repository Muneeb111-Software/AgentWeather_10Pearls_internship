# AgentWeather

AI-powered 24-hour weather and air-quality forecasting platform

## Project Overview

AgentWeather provides AI-powered 24-hour weather and air-quality forecasting for Abbottabad, Pakistan using machine learning and AI agents.

## Technology Stack

- Python
- Scikit-learn
- TensorFlow
- SARIMAX
- Hopsworks
- LangGraph
- Groq
- Streamlit
- GitHub Actions

## Data Sources

- **Open-Meteo Historical Weather API** (`archive-api.open-meteo.com/v1/archive`)
- **Open-Meteo Air Quality API** (`air-quality-api.open-meteo.com/v1/air-quality`) using the `cams_global` domain

> **Note:** CAMS Global air-quality values are atmospheric model estimates, **not** ground-station observations.

## Historical Dataset

- **Location:** Abbottabad, Pakistan
- **Coordinates:** `34.1688`, `73.2215`
- **Period:** `2022-08-05` to `2025-12-31`
- **Timezone:** `UTC`
- **Weather records:** 29,880 hourly records
- **Air-quality records:** 29,880 hourly records
- **Weather variables:** temperature (`temperature_2m`), relative humidity (`relative_humidity_2m`), precipitation (`precipitation`), rain (`rain`), pressure (`pressure_msl`), cloud cover (`cloud_cover`), wind speed (`wind_speed_10m`), wind direction (`wind_direction_10m`), wind gusts (`wind_gusts_10m`)
- **Air-quality variables:** PM2.5 (`pm2_5`), PM10 (`pm10`), US AQI (`us_aqi`)

## Data Storage

- **Raw JSON files:** Stored in `data/raw/` (full API responses including metadata).
- **Processed CSV files:** Stored in `data/processed/` (validated hourly tabular datasets).
- **Version control:** The `data/raw/` and `data/processed/` directories are excluded from Git through `.gitignore`.

## Running Historical Ingestion

Run the controlled historical ingestion script from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe src\agentweather\ingestion\run_historical_ingestion.py
```

Before making any API requests, the runner checks whether any of the four expected output files already exist and aborts with an error if a file is present. This overwrite protection prevents accidental replacement of existing output files.

## Project Status

- **Phase 0:** Completed.
- **Phase 1:** Historical data ingestion completed; documentation and Git review in progress.
- **Phase 2:** Preprocessing and EDA — upcoming.

## Developer

AI/ML Engineering Project
