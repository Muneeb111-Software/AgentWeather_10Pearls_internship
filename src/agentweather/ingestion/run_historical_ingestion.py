"""Controlled historical ingestion runner for Abbottabad weather and air-quality data."""

import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.ingestion.open_meteo_air_quality import (
    convert_to_dataframe as convert_air_quality_to_dataframe,
    fetch_historical_air_quality,
    save_processed_air_quality_csv,
    save_raw_air_quality_json,
    validate_air_quality_dataframe,
)
from agentweather.ingestion.open_meteo_weather import (
    convert_to_dataframe as convert_weather_to_dataframe,
    fetch_historical_weather,
    save_processed_weather_csv,
    save_raw_weather_json,
    validate_weather_dataframe,
)

START_DATE = "2022-08-05"
END_DATE = "2025-12-31"
EXPECTED_RECORDS = 29_880


def get_expected_output_paths(start_date: str, end_date: str) -> list[Path]:
    """Return the four output file paths expected for a given ingestion date range."""
    project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    return [
        raw_dir / f"abbottabad_open_meteo_weather_{start_date}_to_{end_date}.json",
        processed_dir / f"abbottabad_open_meteo_weather_{start_date}_to_{end_date}.csv",
        raw_dir / f"abbottabad_open_meteo_air_quality_{start_date}_to_{end_date}.json",
        processed_dir / f"abbottabad_open_meteo_air_quality_{start_date}_to_{end_date}.csv",
    ]


def check_output_files_do_not_exist(start_date: str, end_date: str) -> None:
    """Abort before making API requests if any expected output file already exists."""
    expected_paths = get_expected_output_paths(start_date, end_date)
    existing_paths = [path for path in expected_paths if path.exists()]
    if existing_paths:
        formatted_paths = "\n".join(f"  - {path}" for path in existing_paths)
        raise FileExistsError(
            "Overwrite protection triggered. The following output file(s) already exist:\n"
            f"{formatted_paths}"
        )


def validate_matching_timestamps(
    weather_df: pd.DataFrame,
    air_quality_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> None:
    """Verify weather and air-quality timestamps match identically and span the full range."""
    if not weather_df["time"].equals(air_quality_df["time"]):
        raise ValueError(
            "Timestamp mismatch: weather and air-quality hourly timestamps "
            "are not identical in the same order."
        )

    expected_start = pd.Timestamp(f"{start_date} 00:00:00")
    expected_end = pd.Timestamp(f"{end_date} 23:00:00")

    first_timestamp = weather_df["time"].iloc[0]
    if first_timestamp != expected_start:
        raise ValueError(
            f"Expected first timestamp {expected_start}, got {first_timestamp}."
        )

    last_timestamp = weather_df["time"].iloc[-1]
    if last_timestamp != expected_end:
        raise ValueError(
            f"Expected last timestamp {expected_end}, got {last_timestamp}."
        )


def main() -> int:
    """Orchestrate sequential historical weather and air-quality ingestion (UTC)."""
    print(f"Starting historical ingestion for {START_DATE} to {END_DATE} (UTC)...")

    try:
        print("Checking overwrite protection for expected output files...")
        check_output_files_do_not_exist(START_DATE, END_DATE)

        print("Fetching historical weather data...")
        weather_data = fetch_historical_weather(START_DATE, END_DATE)
        print("Converting weather response to DataFrame...")
        weather_df = convert_weather_to_dataframe(weather_data)
        print("Validating weather DataFrame...")
        validate_weather_dataframe(weather_df)
        if len(weather_df) != EXPECTED_RECORDS:
            raise ValueError(
                f"Expected {EXPECTED_RECORDS} weather records, got {len(weather_df)}."
            )

        print("Fetching historical air-quality data (CAMS Global model estimates)...")
        air_quality_data = fetch_historical_air_quality(START_DATE, END_DATE)
        print("Converting air-quality response to DataFrame...")
        air_quality_df = convert_air_quality_to_dataframe(air_quality_data)
        print("Validating air-quality DataFrame...")
        validate_air_quality_dataframe(air_quality_df)
        if len(air_quality_df) != EXPECTED_RECORDS:
            raise ValueError(
                f"Expected {EXPECTED_RECORDS} air-quality records, got {len(air_quality_df)}."
            )

        print("Verifying exact timestamp alignment across both datasets...")
        validate_matching_timestamps(weather_df, air_quality_df, START_DATE, END_DATE)

        print("Both datasets validated. Saving raw JSON and processed CSV files...")
        weather_raw_path = save_raw_weather_json(weather_data)
        weather_csv_path = save_processed_weather_csv(weather_df)
        air_quality_raw_path = save_raw_air_quality_json(air_quality_data)
        air_quality_csv_path = save_processed_air_quality_csv(air_quality_df)
    except Exception as exc:
        print(f"Ingestion aborted: {exc}", file=sys.stderr)
        return 1

    print("\nHistorical ingestion completed successfully.")
    print(f"Weather records:     {len(weather_df)} (expected {EXPECTED_RECORDS})")
    print(f"Air-quality records: {len(air_quality_df)} (expected {EXPECTED_RECORDS})")
    print(f"Weather raw JSON:     {weather_raw_path}")
    print(f"Weather CSV:          {weather_csv_path}")
    print(f"Air-quality raw JSON: {air_quality_raw_path}")
    print(f"Air-quality CSV:      {air_quality_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
