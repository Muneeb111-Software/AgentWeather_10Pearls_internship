"""Open-Meteo CAMS Global UV index ingestion module for Abbottabad.

Note: CAMS Global ``uv_index`` and ``uv_index_clear_sky`` values are
atmospheric model estimates, not ground-station radiometer observations.
"""

import json
from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
DEFAULT_START_DATE = "2022-08-05"
DEFAULT_END_DATE = "2025-12-31"
EXPECTED_RECORDS = 29_880


def get_expected_output_paths(
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> list[Path]:
    """Return the expected raw JSON and processed CSV paths for UV ingestion."""
    project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    return [
        raw_dir / f"abbottabad_open_meteo_uv_{start_date}_to_{end_date}.json",
        processed_dir / f"abbottabad_open_meteo_uv_{start_date}_to_{end_date}.csv",
    ]


def check_output_files_do_not_exist(
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> None:
    """Abort if any expected UV output file already exists."""
    expected_paths = get_expected_output_paths(start_date, end_date)
    existing_paths = [path for path in expected_paths if path.exists()]
    if existing_paths:
        formatted = "\n".join(f"  - {path}" for path in existing_paths)
        raise FileExistsError(
            "Overwrite protection triggered. The following UV output file(s) already exist:\n"
            f"{formatted}"
        )


def fetch_historical_uv(
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> dict:
    """Fetch historical hourly CAMS Global UV index estimates for Abbottabad (UTC)."""
    hourly_variables = [
        "uv_index",
        "uv_index_clear_sky",
    ]

    params = {
        "latitude": 34.1688,
        "longitude": 73.2215,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(hourly_variables),
        "domains": "cams_global",
        "timezone": "UTC",
    }

    response = requests.get(OPEN_METEO_AIR_QUALITY_URL, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def convert_to_dataframe(data: dict) -> pd.DataFrame:
    """Convert hourly Open-Meteo UV data into a Pandas DataFrame."""
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df[["time", "uv_index", "uv_index_clear_sky"]]


def validate_uv_dataframe(
    df: pd.DataFrame,
    expected_records: int | None = EXPECTED_RECORDS,
) -> None:
    """Validate schema, UTC hourly timestamps, types, completeness, and non-negativity."""
    if df.empty:
        raise ValueError("UV DataFrame is empty.")

    required_columns = ["time", "uv_index", "uv_index_clear_sky"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_columns)}."
        )

    if pd.api.types.is_bool_dtype(df["time"]) or pd.api.types.is_numeric_dtype(df["time"]):
        raise ValueError("Column 'time' must contain valid UTC datetime values.")

    timestamps = pd.to_datetime(df["time"], errors="coerce")
    missing_time_count = int(timestamps.isna().sum())
    if missing_time_count > 0:
        raise ValueError(
            f"Column 'time' has {missing_time_count} missing or invalid timestamp(s)."
        )

    if timestamps.dt.tz is not None and str(timestamps.dt.tz) != "UTC":
        raise ValueError(
            f"Column 'time' must be in UTC, got timezone '{timestamps.dt.tz}'."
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

    if expected_records is not None and len(df) != expected_records:
        raise ValueError(
            f"Expected {expected_records} UV records, got {len(df)}."
        )

    for column in ["uv_index", "uv_index_clear_sky"]:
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


def save_raw_uv_json(data: dict) -> Path:
    """Save the raw Open-Meteo UV API response JSON under data/raw/ without overwriting."""
    times = data["hourly"]["time"]
    if not times:
        raise ValueError("Cannot derive date range: data['hourly']['time'] is empty.")

    start_date = times[0][:10]
    end_date = times[-1][:10]

    project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    file_path = raw_dir / f"abbottabad_open_meteo_uv_{start_date}_to_{end_date}.json"
    if file_path.exists():
        raise FileExistsError(
            f"Overwrite protection triggered: raw UV file already exists at {file_path}"
        )

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    return file_path


def save_processed_uv_csv(df: pd.DataFrame) -> Path:
    """Save the processed hourly UV DataFrame as a CSV under data/processed/ without overwriting."""
    if df.empty:
        raise ValueError("Cannot derive date range: UV DataFrame is empty.")

    times = pd.to_datetime(df["time"])
    start_date = times.min().strftime("%Y-%m-%d")
    end_date = times.max().strftime("%Y-%m-%d")

    project_root = Path(__file__).resolve().parents[3]
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    file_path = processed_dir / f"abbottabad_open_meteo_uv_{start_date}_to_{end_date}.csv"
    if file_path.exists():
        raise FileExistsError(
            f"Overwrite protection triggered: processed UV CSV already exists at {file_path}"
        )

    df.to_csv(file_path, index=False)

    return file_path
