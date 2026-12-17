"""Prepare leakage-free 24-hour multi-horizon target datasets for AgentWeather.

Builds future hourly target tables (horizons ``h01`` through ``h24``) on the
complete continuous UTC timeline before filtering by forecast-origin split
boundaries (train, validation, test) with 24-hour purge gaps.

Notes:
- Target values remain in their original physical units (no scaling, no log1p,
  and no wind-direction sin/cos encoding in Phase 2).
- ``rain_flag`` preserves binary 0/1 labels (``rain >= 0.1 mm``).
- ``us_aqi`` and ``uv_index`` are CAMS Global atmospheric model estimates, not
  ground-station measurements.
"""

import sys
from pathlib import Path

import pandas as pd

EXPECTED_RECORDS = 29_880
HORIZONS = list(range(1, 25))

TARGET_VARIABLES = [
    "us_aqi",
    "temperature_2m",
    "precipitation",
    "rain_flag",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
]

TARGET_COLUMNS = [
    f"{variable}_h{horizon:02d}"
    for variable in TARGET_VARIABLES
    for horizon in HORIZONS
]

FINAL_TARGET_COLUMNS = ["origin_time", *TARGET_COLUMNS]

SPLIT_CONFIGS = {
    "train": {
        "start": pd.Timestamp("2022-08-05 00:00:00", tz="UTC"),
        "end": pd.Timestamp("2024-05-31 23:00:00", tz="UTC"),
        "expected_rows": 15_984,
        "filename": "targets_train_2022-08-05_to_2024-05-31.csv",
    },
    "validation": {
        "start": pd.Timestamp("2024-06-02 00:00:00", tz="UTC"),
        "end": pd.Timestamp("2024-12-30 23:00:00", tz="UTC"),
        "expected_rows": 5_088,
        "filename": "targets_validation_2024-06-02_to_2024-12-30.csv",
    },
    "test": {
        "start": pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        "end": pd.Timestamp("2025-12-30 23:00:00", tz="UTC"),
        "expected_rows": 8_736,
        "filename": "targets_test_2025-01-01_to_2025-12-30.csv",
    },
}


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[3]


def get_input_path() -> Path:
    """Return the verified Phase 2 merged base CSV path."""
    return (
        get_project_root()
        / "data"
        / "processed"
        / "abbottabad_merged_base_2022-08-05_to_2025-12-31.csv"
    )


def get_output_paths() -> dict[str, Path]:
    """Return expected output CSV paths for train, validation, and test targets."""
    processed_dir = get_project_root() / "data" / "processed"
    return {
        split_name: processed_dir / str(config["filename"])
        for split_name, config in SPLIT_CONFIGS.items()
    }


def check_outputs_do_not_exist(output_paths: dict[str, Path] | None = None) -> None:
    """Abort before processing or writing if any target output CSV already exists."""
    paths = output_paths or get_output_paths()
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Overwrite protection triggered. The following target file(s) already exist:\n"
            f"{formatted}"
        )


def load_merged_base_utc(path: Path | None = None) -> pd.DataFrame:
    """Load the merged base CSV and parse ``time`` explicitly as UTC-aware datetime."""
    source_path = path or get_input_path()
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing merged base dataset: {source_path}")

    df = pd.read_csv(source_path)
    required = ["time", *TARGET_VARIABLES]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Merged base dataset is missing required column(s): {', '.join(missing)}."
        )

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    return df


def validate_base_dataframe(
    df: pd.DataFrame,
    expected_records: int | None = EXPECTED_RECORDS,
) -> None:
    """Validate completeness, UTC hourly continuity, and physical target bounds."""
    if df.empty:
        raise ValueError("Merged base DataFrame is empty.")

    required = ["time", *TARGET_VARIABLES]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Merged base DataFrame is missing required column(s): {', '.join(missing)}."
        )

    for col in required:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            raise ValueError(f"Column '{col}' has {missing_count} missing value(s).")

    if expected_records is not None and len(df) != expected_records:
        raise ValueError(
            f"Expected {expected_records} rows in merged base dataset, got {len(df)}."
        )

    if not isinstance(df["time"].dtype, pd.DatetimeTZDtype) or str(df["time"].dt.tz) != "UTC":
        raise ValueError(
            f"Column 'time' must be UTC-aware datetime, got '{df['time'].dtype}'."
        )

    dup_count = int(df["time"].duplicated().sum())
    if dup_count > 0:
        raise ValueError(f"Column 'time' has {dup_count} duplicate timestamp(s).")

    if not (df["time"].diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Column 'time' must contain continuous hourly UTC timestamps with no gaps."
        )

    if not set(df["rain_flag"].unique()).issubset({0, 1}):
        raise ValueError("Column 'rain_flag' must contain only binary values 0 and 1.")

    for col in ["precipitation", "us_aqi", "uv_index", "wind_speed_10m"]:
        if (df[col] < 0).any():
            raise ValueError(f"Column '{col}' contains negative values.")

    for col, upper in [("relative_humidity_2m", 100), ("wind_direction_10m", 360)]:
        if ((df[col] < 0) | (df[col] > upper)).any():
            raise ValueError(f"Column '{col}' contains values outside [0, {upper}].")


def build_full_horizon_targets(
    df: pd.DataFrame,
    expected_records: int | None = EXPECTED_RECORDS,
) -> pd.DataFrame:
    """Construct h01..h24 future targets on the complete continuous timeline."""
    ordered = df.copy()
    if "time" in ordered.columns and not isinstance(ordered["time"].dtype, pd.DatetimeTZDtype):
        ordered["time"] = pd.to_datetime(ordered["time"], utc=True, errors="coerce")

    ordered = ordered.sort_values("time").reset_index(drop=True)
    validate_base_dataframe(ordered, expected_records=expected_records)

    origin_time = ordered["time"]
    columns_data: dict[str, pd.Series] = {"origin_time": origin_time}

    # Verify exact timestamp alignment for every horizon h in 1..24 before extracting values.
    for horizon in HORIZONS:
        shifted_time = origin_time.shift(-horizon)
        valid_mask = shifted_time.notna()
        expected_target_time = origin_time[valid_mask] + pd.Timedelta(hours=horizon)
        if not shifted_time[valid_mask].equals(expected_target_time):
            raise ValueError(
                f"Horizon h{horizon:02d} timestamp alignment assertion failed."
            )

    for variable in TARGET_VARIABLES:
        source_series = ordered[variable]
        for horizon in HORIZONS:
            col_name = f"{variable}_h{horizon:02d}"
            columns_data[col_name] = source_series.shift(-horizon)

    full_targets = pd.DataFrame(columns_data)
    return full_targets[FINAL_TARGET_COLUMNS]


def validate_split_target_dataframe(
    split_df: pd.DataFrame,
    split_name: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    expected_rows: int,
) -> None:
    """Validate schema, dimensions, UTC continuity, completeness, and binary labels."""
    if list(split_df.columns) != FINAL_TARGET_COLUMNS:
        raise ValueError(
            f"{split_name} target columns do not match expected 193-column schema."
        )

    if len(split_df) != expected_rows:
        raise ValueError(
            f"{split_name} expected {expected_rows} rows, got {len(split_df)}."
        )

    if split_df.isna().any().any():
        missing_cols = split_df.columns[split_df.isna().any()].tolist()
        raise ValueError(
            f"{split_name} contains missing values in column(s): {', '.join(missing_cols[:5])}"
        )

    origins = split_df["origin_time"]
    if not isinstance(origins.dtype, pd.DatetimeTZDtype) or str(origins.dt.tz) != "UTC":
        raise ValueError(f"{split_name} origin_time must be UTC-aware datetime.")

    if origins.iloc[0] != start_ts or origins.iloc[-1] != end_ts:
        raise ValueError(
            f"{split_name} boundary mismatch: expected {start_ts}..{end_ts}, "
            f"got {origins.iloc[0]}..{origins.iloc[-1]}."
        )

    if int(origins.duplicated().sum()) > 0:
        raise ValueError(f"{split_name} contains duplicate origin_time values.")

    if not (origins.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{split_name} origin_time values are not continuous hourly UTC.")

    for horizon in HORIZONS:
        col = f"rain_flag_h{horizon:02d}"
        if not set(split_df[col].unique()).issubset({0, 1}):
            raise ValueError(f"{split_name} column '{col}' must contain only 0 and 1.")


def filter_and_validate_split_targets(full_targets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Slice complete-timeline targets by origin_time and validate all splits in memory."""
    split_dfs: dict[str, pd.DataFrame] = {}

    for split_name, config in SPLIT_CONFIGS.items():
        start_ts = config["start"]
        end_ts = config["end"]
        expected_rows = int(config["expected_rows"])

        mask = (full_targets["origin_time"] >= start_ts) & (
            full_targets["origin_time"] <= end_ts
        )
        split_df = (
            full_targets.loc[mask]
            .sort_values("origin_time")
            .reset_index(drop=True)
            .copy()
        )

        # Preserve integer dtype for binary rain_flag horizons after shift(-h) introduced tail NaNs.
        for horizon in HORIZONS:
            col = f"rain_flag_h{horizon:02d}"
            split_df[col] = split_df[col].astype("int64")

        validate_split_target_dataframe(
            split_df=split_df,
            split_name=split_name,
            start_ts=start_ts,
            end_ts=end_ts,
            expected_rows=expected_rows,
        )
        split_dfs[split_name] = split_df

    # Verify purge gaps prevent any split target timestamp from appearing as a later split's origin.
    train_targets = {
        t0 + pd.Timedelta(hours=h)
        for t0 in split_dfs["train"]["origin_time"]
        for h in HORIZONS
    }
    val_origins = set(split_dfs["validation"]["origin_time"])
    test_origins = set(split_dfs["test"]["origin_time"])

    if train_targets & val_origins:
        raise ValueError("Leakage check failed: train target timestamps overlap validation origins.")

    val_targets = {
        t0 + pd.Timedelta(hours=h)
        for t0 in split_dfs["validation"]["origin_time"]
        for h in HORIZONS
    }
    if val_targets & test_origins:
        raise ValueError("Leakage check failed: validation target timestamps overlap test origins.")

    return split_dfs


def save_target_splits(
    split_dfs: dict[str, pd.DataFrame],
    output_paths: dict[str, Path] | None = None,
) -> dict[str, Path]:
    """Write all validated target split DataFrames to CSV without overwriting existing files."""
    paths = output_paths or get_output_paths()
    check_outputs_do_not_exist(paths)

    saved: dict[str, Path] = {}
    for split_name, path in paths.items():
        if split_name not in split_dfs:
            raise KeyError(f"Missing validated DataFrame for split '{split_name}'.")
        path.parent.mkdir(parents=True, exist_ok=True)
        split_dfs[split_name].to_csv(path, index=False)
        saved[split_name] = path

    return saved


def main() -> int:
    """Orchestrate Phase 2 target preparation, validation, splitting, and saving."""
    try:
        output_paths = get_output_paths()
        check_outputs_do_not_exist(output_paths)

        base_df = load_merged_base_utc()
        full_targets = build_full_horizon_targets(base_df)
        split_dfs = filter_and_validate_split_targets(full_targets)
        saved_paths = save_target_splits(split_dfs, output_paths)
    except Exception as exc:
        print(f"Target preparation aborted: {exc}", file=sys.stderr)
        return 1

    print("Phase 2 forecasting target datasets created successfully:")
    for split_name, path in saved_paths.items():
        print(f"  {split_name:<10}: shape={split_dfs[split_name].shape} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
