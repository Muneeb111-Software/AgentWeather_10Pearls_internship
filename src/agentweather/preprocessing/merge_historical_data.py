"""Merge validated historical weather, air-quality, and UV datasets for Abbottabad.

Creates the Phase 2 merged chronological base dataset (UTC) while keeping
all Phase 1 raw JSON and processed CSV files unchanged.

Note: CAMS Global air-quality (``pm2_5``, ``pm10``, ``us_aqi``) and UV
(``uv_index``, ``uv_index_clear_sky``) values are atmospheric model estimates,
not ground-station observations.
"""

import sys
from pathlib import Path

import pandas as pd

EXPECTED_RECORDS = 29_880

WEATHER_COLUMNS = [
    "time",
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

AIR_QUALITY_COLUMNS = [
    "time",
    "pm2_5",
    "pm10",
    "us_aqi",
]

UV_COLUMNS = [
    "time",
    "uv_index",
    "uv_index_clear_sky",
]

FINAL_COLUMNS = [
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "pm2_5",
    "pm10",
    "us_aqi",
    "uv_index",
    "uv_index_clear_sky",
    "rain_flag",
]


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[3]


def get_input_paths() -> dict[str, Path]:
    """Return expected Phase 1 processed CSV paths for weather, air quality, and UV."""
    processed_dir = get_project_root() / "data" / "processed"
    return {
        "weather": processed_dir / "abbottabad_open_meteo_weather_2022-08-05_to_2025-12-31.csv",
        "air_quality": processed_dir / "abbottabad_open_meteo_air_quality_2022-08-05_to_2025-12-31.csv",
        "uv": processed_dir / "abbottabad_open_meteo_uv_2022-08-05_to_2025-12-31.csv",
    }


def get_output_path() -> Path:
    """Return the output CSV path for the Phase 2 merged base dataset."""
    return (
        get_project_root()
        / "data"
        / "processed"
        / "abbottabad_merged_base_2022-08-05_to_2025-12-31.csv"
    )


def check_output_does_not_exist(output_path: Path | None = None) -> None:
    """Abort if the merged base dataset CSV already exists."""
    target = output_path or get_output_path()
    if target.exists():
        raise FileExistsError(
            f"Overwrite protection triggered: merged dataset already exists at {target}"
        )


def load_csv_utc(path: Path, expected_columns: list[str], dataset_name: str) -> pd.DataFrame:
    """Load a processed CSV file and parse its ``time`` column as UTC-aware datetime."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing required {dataset_name} CSV file: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{dataset_name} CSV is missing required column(s): {', '.join(missing_cols)}."
        )

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    return df


def validate_source_dataframe(
    df: pd.DataFrame,
    expected_columns: list[str],
    dataset_name: str,
    expected_records: int | None = EXPECTED_RECORDS,
) -> None:
    """Validate schema, record count, UTC continuity, duplicates, and completeness."""
    if df.empty:
        raise ValueError(f"{dataset_name} DataFrame is empty.")

    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{dataset_name} DataFrame is missing column(s): {', '.join(missing_cols)}."
        )

    for col in expected_columns:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            raise ValueError(
                f"{dataset_name} column '{col}' has {missing_count} missing value(s)."
            )

    if expected_records is not None and len(df) != expected_records:
        raise ValueError(
            f"{dataset_name} expected {expected_records} rows, got {len(df)}."
        )

    if not isinstance(df["time"].dtype, pd.DatetimeTZDtype) or str(df["time"].dt.tz) != "UTC":
        raise ValueError(
            f"{dataset_name} column 'time' must be UTC-aware datetime, got '{df['time'].dtype}'."
        )

    duplicate_count = int(df["time"].duplicated().sum())
    if duplicate_count > 0:
        raise ValueError(
            f"{dataset_name} column 'time' has {duplicate_count} duplicate timestamp(s)."
        )

    if not (df["time"].diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(
            f"{dataset_name} column 'time' must contain continuous hourly UTC timestamps."
        )


def validate_matching_timestamps(
    weather_df: pd.DataFrame,
    air_quality_df: pd.DataFrame,
    uv_df: pd.DataFrame,
) -> None:
    """Verify all three DataFrames share the exact same hourly UTC timestamps."""
    weather_times = weather_df["time"].reset_index(drop=True)
    air_quality_times = air_quality_df["time"].reset_index(drop=True)
    uv_times = uv_df["time"].reset_index(drop=True)

    if not weather_times.equals(air_quality_times):
        raise ValueError(
            "Timestamp mismatch between weather and air-quality datasets."
        )

    if not weather_times.equals(uv_times):
        raise ValueError(
            "Timestamp mismatch between weather and UV datasets."
        )


def merge_historical_dataframes(
    weather_df: pd.DataFrame,
    air_quality_df: pd.DataFrame,
    uv_df: pd.DataFrame,
    expected_records: int | None = EXPECTED_RECORDS,
) -> pd.DataFrame:
    """Validate and inner-merge weather, air-quality, and UV DataFrames on UTC ``time``."""
    weather = weather_df.copy()
    air_quality = air_quality_df.copy()
    uv = uv_df.copy()

    for df in (weather, air_quality, uv):
        if "time" in df.columns and not isinstance(df["time"].dtype, pd.DatetimeTZDtype):
            df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")

    validate_source_dataframe(weather, WEATHER_COLUMNS, "Weather", expected_records)
    validate_source_dataframe(air_quality, AIR_QUALITY_COLUMNS, "Air-quality", expected_records)
    validate_source_dataframe(uv, UV_COLUMNS, "UV", expected_records)
    validate_matching_timestamps(weather, air_quality, uv)

    merged = pd.merge(
        weather,
        air_quality,
        on="time",
        how="inner",
        validate="one_to_one",
    )
    merged = pd.merge(
        merged,
        uv,
        on="time",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(weather):
        raise ValueError(
            f"Merge row count mismatch: expected {len(weather)}, got {len(merged)}."
        )

    merged = merged.sort_values("time").reset_index(drop=True)
    merged["rain_flag"] = (merged["rain"] >= 0.1).astype(int)
    merged = merged.drop(columns=["rain"])

    return merged[FINAL_COLUMNS]


def save_merged_dataset(df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Save the merged base dataset CSV without overwriting an existing file."""
    target = output_path or get_output_path()
    check_output_does_not_exist(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def main() -> int:
    """Load, validate, merge, and save the historical base dataset."""
    try:
        output_path = get_output_path()
        check_output_does_not_exist(output_path)

        input_paths = get_input_paths()
        weather_df = load_csv_utc(input_paths["weather"], WEATHER_COLUMNS, "Weather")
        air_quality_df = load_csv_utc(
            input_paths["air_quality"], AIR_QUALITY_COLUMNS, "Air-quality"
        )
        uv_df = load_csv_utc(input_paths["uv"], UV_COLUMNS, "UV")

        merged_df = merge_historical_dataframes(weather_df, air_quality_df, uv_df)
        saved_path = save_merged_dataset(merged_df, output_path)
    except Exception as exc:
        print(f"Merge aborted: {exc}", file=sys.stderr)
        return 1

    print(f"Merged base dataset saved successfully to: {saved_path}")
    print(f"Shape: {merged_df.shape}")
    print(f"Columns: {list(merged_df.columns)}")
    print(f"Rain flag positive count: {int(merged_df['rain_flag'].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
