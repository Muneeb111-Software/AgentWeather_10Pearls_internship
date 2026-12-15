import json
from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_historical_weather() -> dict:
    """Fetch initial historical hourly weather data for Abbottabad."""
    hourly_variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "rain",
        "pressure_msl",
        "cloud_cover",
        "wind_speed_10m",
        "wind_direction_10m",
        "wind_gusts_10m",
    ]

    params = {
        "latitude": 34.1688,
        "longitude": 73.2215,
        "start_date": "2025-01-01",
        "end_date": "2025-01-07",
        "hourly": ",".join(hourly_variables),
        "timezone": "Asia/Karachi",
    }

    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def convert_to_dataframe(data: dict) -> pd.DataFrame:
    """Convert hourly Open-Meteo weather data into a Pandas DataFrame."""
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def validate_weather_dataframe(df: pd.DataFrame) -> None:
    """Validate physical range rules for each hourly weather column."""
    rules = {
        "temperature_2m": (-90, 60),
        "relative_humidity_2m": (0, 100),
        "precipitation": (0, None),
        "rain": (0, None),
        "pressure_msl": (800, 1100),
        "cloud_cover": (0, 100),
        "wind_speed_10m": (0, None),
        "wind_direction_10m": (0, 360),
        "wind_gusts_10m": (0, None),
    }

    for column, (min_val, max_val) in rules.items():
        series = df[column]
        invalid_mask = series < min_val
        if max_val is not None:
            invalid_mask = invalid_mask | (series > max_val)

        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            bound_desc = (
                f"between {min_val} and {max_val}"
                if max_val is not None
                else f">= {min_val}"
            )
            raise ValueError(
                f"Column '{column}' has {invalid_count} invalid value(s); "
                f"expected values {bound_desc}."
            )


def save_raw_weather_json(data: dict) -> Path:
    """Save the raw Open-Meteo API response JSON under data/raw/."""
    times = data["hourly"]["time"]
    if not times:
        raise ValueError("Cannot derive date range: data['hourly']['time'] is empty.")

    start_date = times[0][:10]
    end_date = times[-1][:10]

    project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    file_path = raw_dir / f"abbottabad_open_meteo_weather_{start_date}_to_{end_date}.json"
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    return file_path


def save_processed_weather_csv(df: pd.DataFrame) -> Path:
    """Save the processed hourly weather DataFrame as a CSV under data/processed/."""
    if df.empty:
        raise ValueError("Cannot derive date range: weather DataFrame is empty.")

    times = pd.to_datetime(df["time"])
    start_date = times.min().strftime("%Y-%m-%d")
    end_date = times.max().strftime("%Y-%m-%d")

    project_root = Path(__file__).resolve().parents[3]
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    file_path = processed_dir / f"abbottabad_open_meteo_weather_{start_date}_to_{end_date}.csv"
    df.to_csv(file_path, index=False)

    return file_path
