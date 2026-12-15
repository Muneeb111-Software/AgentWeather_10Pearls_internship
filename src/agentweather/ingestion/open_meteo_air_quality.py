import json
from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def fetch_historical_air_quality(start_date: str, end_date: str) -> dict:
    """Fetch historical hourly air-quality data for Abbottabad."""
    hourly_variables = [
        "pm2_5",
        "pm10",
        "us_aqi",
    ]

    params = {
        "latitude": 34.1688,
        "longitude": 73.2215,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(hourly_variables),
        "domains": "cams_global",
        # Both weather and air-quality timestamps are requested in UTC
        # so timestamps remain consistent across both datasets.
        "timezone": "UTC",
    }

    response = requests.get(OPEN_METEO_AIR_QUALITY_URL, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def convert_to_dataframe(data: dict) -> pd.DataFrame:
    """Convert hourly Open-Meteo air-quality data into a Pandas DataFrame."""
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def validate_air_quality_dataframe(df: pd.DataFrame) -> None:
    """Validate schema, timestamps, numeric types, completeness, and non-negative values."""
    if df.empty:
        raise ValueError("Air-quality DataFrame is empty.")

    required_columns = ["time", "pm2_5", "pm10", "us_aqi"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_columns)}."
        )

    if pd.api.types.is_bool_dtype(df["time"]) or pd.api.types.is_numeric_dtype(df["time"]):
        raise ValueError("Column 'time' must contain valid datetime values.")

    timestamps = pd.to_datetime(df["time"], errors="coerce")
    missing_time_count = int(timestamps.isna().sum())
    if missing_time_count > 0:
        raise ValueError(
            f"Column 'time' has {missing_time_count} missing or invalid timestamp(s)."
        )

    duplicate_count = int(timestamps.duplicated().sum())
    if duplicate_count > 0:
        raise ValueError(
            f"Column 'time' has {duplicate_count} duplicate timestamp(s)."
        )

    if not (timestamps.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Column 'time' must contain continuous hourly timestamps with no missing steps."
        )

    non_negative_columns = ["pm2_5", "pm10", "us_aqi"]
    for column in non_negative_columns:
        series = df[column]

        missing_count = int(series.isna().sum())
        if missing_count > 0:
            raise ValueError(
                f"Column '{column}' has {missing_count} missing value(s)."
            )

        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise ValueError(
                f"Column '{column}' must contain numeric values (no booleans or non-numeric entries)."
            )

        invalid_count = int((series < 0).sum())
        if invalid_count > 0:
            raise ValueError(
                f"Column '{column}' has {invalid_count} invalid value(s); "
                "expected values >= 0."
            )


def save_raw_air_quality_json(data: dict) -> Path:
    """Save the raw Open-Meteo air-quality API response JSON under data/raw/."""
    times = data["hourly"]["time"]
    if not times:
        raise ValueError("Cannot derive date range: data['hourly']['time'] is empty.")

    start_date = times[0][:10]
    end_date = times[-1][:10]

    project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    file_path = raw_dir / f"abbottabad_open_meteo_air_quality_{start_date}_to_{end_date}.json"
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    return file_path


def save_processed_air_quality_csv(df: pd.DataFrame) -> Path:
    """Save the processed hourly air-quality DataFrame as a CSV under data/processed/."""
    if df.empty:
        raise ValueError("Cannot derive date range: air-quality DataFrame is empty.")

    times = pd.to_datetime(df["time"])
    start_date = times.min().strftime("%Y-%m-%d")
    end_date = times.max().strftime("%Y-%m-%d")

    project_root = Path(__file__).resolve().parents[3]
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    file_path = processed_dir / f"abbottabad_open_meteo_air_quality_{start_date}_to_{end_date}.csv"
    df.to_csv(file_path, index=False)

    return file_path
