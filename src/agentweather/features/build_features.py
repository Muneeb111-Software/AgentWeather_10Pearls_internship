"""Build leakage-free historical feature datasets for AgentWeather Phase 3.

Generates 91 causal features across the complete 29,880-row UTC merged base
timeline (2022-08-05 through 2025-12-31) before slicing by forecast-origin
split boundaries (train, validation, test).

Operational backtesting convention:
- At every forecast origin ``t0`` (``origin_time`` in UTC), features use only
  observations and CAMS Global estimates with timestamps ``t <= t0``.
- Rolling windows end at ``t0`` and include ``t0`` (``rolling(window=W, min_periods=W)``).
- ``pm2_5``, ``pm10``, ``us_aqi``, ``uv_index``, and ``uv_index_clear_sky``
  are CAMS Global atmospheric model estimates, not ground-station observations.
"""

import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

EXPECTED_BASE_RECORDS = 29_880
MAX_LAG_HOURS = 168
PKT_TIMEZONE = ZoneInfo("Asia/Karachi")

MAGNUS_A = 17.625
MAGNUS_B = 243.04

BASE_REQUIRED_COLUMNS = [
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

CALENDAR_FEATURES = [
    "hour_sin_pkt",
    "hour_cos_pkt",
    "dow_sin_pkt",
    "dow_cos_pkt",
    "is_weekend_pkt",
    "doy_sin_pkt",
    "doy_cos_pkt",
]

CURRENT_SCALAR_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain_flag",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_gusts_10m",
    "pm2_5",
    "pm10",
    "us_aqi",
    "uv_index",
    "uv_index_clear_sky",
]

WIND_CIRCULAR_FEATURES = [
    "wind_dir_sin",
    "wind_dir_cos",
]

CURRENT_ORIGIN_FEATURES = [
    *CURRENT_SCALAR_FEATURES,
    *WIND_CIRCULAR_FEATURES,
]

LAG_SPEC: dict[str, list[int]] = {
    "us_aqi": [1, 3, 6, 24, 168],
    "pm2_5": [1, 6, 24, 168],
    "pm10": [1, 6, 24],
    "temperature_2m": [1, 3, 6, 24, 168],
    "relative_humidity_2m": [1, 6, 24],
    "pressure_msl": [3, 6, 24],
    "precipitation": [1, 3, 24],
    "wind_speed_10m": [1, 6, 24],
    "cloud_cover": [1, 6],
    "uv_index": [24],
}

LAG_FEATURES = [
    f"{column}_lag_{lag}h"
    for column, lags in LAG_SPEC.items()
    for lag in lags
]

ROLLING_SPEC: list[tuple[str, str, int, str]] = [
    ("us_aqi", "mean", 24, "us_aqi_roll_mean_24h"),
    ("us_aqi", "std", 24, "us_aqi_roll_std_24h"),
    ("us_aqi", "mean", 168, "us_aqi_roll_mean_168h"),
    ("pm2_5", "mean", 6, "pm2_5_roll_mean_6h"),
    ("pm2_5", "mean", 24, "pm2_5_roll_mean_24h"),
    ("pm2_5", "std", 24, "pm2_5_roll_std_24h"),
    ("pm2_5", "mean", 72, "pm2_5_roll_mean_72h"),
    ("pm2_5", "max", 24, "pm2_5_roll_max_24h"),
    ("pm10", "mean", 24, "pm10_roll_mean_24h"),
    ("pm10", "max", 24, "pm10_roll_max_24h"),
    ("temperature_2m", "mean", 24, "temperature_2m_roll_mean_24h"),
    ("temperature_2m", "min", 24, "temperature_2m_roll_min_24h"),
    ("temperature_2m", "max", 24, "temperature_2m_roll_max_24h"),
    ("temperature_2m", "std", 24, "temperature_2m_roll_std_24h"),
    ("relative_humidity_2m", "mean", 24, "relative_humidity_2m_roll_mean_24h"),
    ("pressure_msl", "mean", 24, "pressure_msl_roll_mean_24h"),
    ("pressure_msl", "std", 24, "pressure_msl_roll_std_24h"),
    ("precipitation", "sum", 3, "precipitation_roll_sum_3h"),
    ("precipitation", "sum", 6, "precipitation_roll_sum_6h"),
    ("precipitation", "sum", 24, "precipitation_roll_sum_24h"),
    ("precipitation", "sum", 72, "precipitation_roll_sum_72h"),
    ("rain_flag", "sum", 6, "rain_flag_wet_hours_6h"),
    ("rain_flag", "sum", 24, "rain_flag_wet_hours_24h"),
    ("rain_flag", "sum", 168, "rain_flag_wet_hours_168h"),
    ("wind_speed_10m", "mean", 6, "wind_speed_10m_roll_mean_6h"),
    ("wind_speed_10m", "mean", 24, "wind_speed_10m_roll_mean_24h"),
    ("wind_speed_10m", "max", 24, "wind_speed_10m_roll_max_24h"),
    ("cloud_cover", "mean", 6, "cloud_cover_roll_mean_6h"),
    ("cloud_cover", "mean", 24, "cloud_cover_roll_mean_24h"),
]

ROLLING_FEATURES = [feature_name for _, _, _, feature_name in ROLLING_SPEC]

INTERACTION_FEATURES = [
    "dew_point_depression",
    "uv_cloud_attenuation",
    "pressure_change_3h",
    "pressure_change_24h",
    "wind_gust_excess",
    "pm25_ventilation_ratio",
    "rh_pm25_interaction",
    "pm10_wet_washout_ratio",
]

FEATURE_COLUMNS = [
    *CALENDAR_FEATURES,
    *CURRENT_ORIGIN_FEATURES,
    *LAG_FEATURES,
    *ROLLING_FEATURES,
    *INTERACTION_FEATURES,
]

FINAL_FEATURE_COLUMNS = ["origin_time", *FEATURE_COLUMNS]

SPLIT_CONFIGS = {
    "train": {
        "start": pd.Timestamp("2022-08-05 00:00:00", tz="UTC"),
        "end": pd.Timestamp("2024-05-31 23:00:00", tz="UTC"),
        "expected_rows": 15_984,
        "warmup_rows": MAX_LAG_HOURS,
        "target_filename": "targets_train_2022-08-05_to_2024-05-31.csv",
        "feature_filename": "features_train_2022-08-05_to_2024-05-31.csv",
    },
    "validation": {
        "start": pd.Timestamp("2024-06-02 00:00:00", tz="UTC"),
        "end": pd.Timestamp("2024-12-30 23:00:00", tz="UTC"),
        "expected_rows": 5_088,
        "warmup_rows": 0,
        "target_filename": "targets_validation_2024-06-02_to_2024-12-30.csv",
        "feature_filename": "features_validation_2024-06-02_to_2024-12-30.csv",
    },
    "test": {
        "start": pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        "end": pd.Timestamp("2025-12-30 23:00:00", tz="UTC"),
        "expected_rows": 8_736,
        "warmup_rows": 0,
        "target_filename": "targets_test_2025-01-01_to_2025-12-30.csv",
        "feature_filename": "features_test_2025-01-01_to_2025-12-30.csv",
    },
}


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[3]


def get_base_input_path() -> Path:
    """Return the merged Phase 2 base CSV path."""
    return (
        get_project_root()
        / "data"
        / "processed"
        / "abbottabad_merged_base_2022-08-05_to_2025-12-31.csv"
    )


def get_target_paths() -> dict[str, Path]:
    """Return existing Phase 2 target CSV paths for split alignment verification."""
    processed_dir = get_project_root() / "data" / "processed"
    return {
        split_name: processed_dir / str(config["target_filename"])
        for split_name, config in SPLIT_CONFIGS.items()
    }


def get_feature_output_paths() -> dict[str, Path]:
    """Return output CSV paths for train, validation, and test features."""
    processed_dir = get_project_root() / "data" / "processed"
    return {
        split_name: processed_dir / str(config["feature_filename"])
        for split_name, config in SPLIT_CONFIGS.items()
    }


def check_outputs_do_not_exist(output_paths: dict[str, Path] | None = None) -> None:
    """Abort before computation or writing if any feature output file already exists."""
    paths = output_paths or get_feature_output_paths()
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Overwrite protection triggered. The following feature file(s) already exist:\n"
            f"{formatted}"
        )


def load_merged_base_utc(path: Path | None = None) -> pd.DataFrame:
    """Load the merged base dataset and parse ``time`` as UTC-aware datetime."""
    source_path = path or get_base_input_path()
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing merged base dataset: {source_path}")

    df = pd.read_csv(source_path)
    missing = [col for col in BASE_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Merged base dataset missing required column(s): {', '.join(missing)}."
        )

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    return df


def validate_base_dataframe(
    df: pd.DataFrame,
    expected_records: int | None = EXPECTED_BASE_RECORDS,
) -> None:
    """Validate schema, completeness, uniqueness, monotonicity, and 1-hour UTC continuity."""
    if df.empty:
        raise ValueError("Merged base DataFrame is empty.")

    missing = [col for col in BASE_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Merged base DataFrame missing required column(s): {', '.join(missing)}."
        )

    for col in BASE_REQUIRED_COLUMNS:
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

    if not df["time"].is_monotonic_increasing:
        raise ValueError("Column 'time' must be sorted in ascending chronological order.")

    dup_count = int(df["time"].duplicated().sum())
    if dup_count > 0:
        raise ValueError(f"Column 'time' has {dup_count} duplicate timestamp(s).")

    if not (df["time"].diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Column 'time' must contain continuous 1-hour UTC timestamps with no gaps."
        )


def compute_calendar_features(utc_times: pd.Series) -> dict[str, pd.Series]:
    """Compute local Asia/Karachi cyclical calendar features and weekend flag."""
    pkt_times = utc_times.dt.tz_convert(PKT_TIMEZONE)

    hour_angle = 2.0 * np.pi * pkt_times.dt.hour / 24.0
    dow_angle = 2.0 * np.pi * pkt_times.dt.day_of_week / 7.0

    days_in_year = np.where(pkt_times.dt.is_leap_year, 366.0, 365.0)
    year_fraction = (pkt_times.dt.day_of_year - 1.0) / days_in_year
    doy_angle = 2.0 * np.pi * year_fraction

    return {
        "hour_sin_pkt": pd.Series(np.sin(hour_angle), index=utc_times.index),
        "hour_cos_pkt": pd.Series(np.cos(hour_angle), index=utc_times.index),
        "dow_sin_pkt": pd.Series(np.sin(dow_angle), index=utc_times.index),
        "dow_cos_pkt": pd.Series(np.cos(dow_angle), index=utc_times.index),
        "is_weekend_pkt": pkt_times.dt.day_of_week.isin([5, 6]).astype("int64"),
        "doy_sin_pkt": pd.Series(np.sin(doy_angle), index=utc_times.index),
        "doy_cos_pkt": pd.Series(np.cos(doy_angle), index=utc_times.index),
    }


def compute_wind_circular_features(wind_direction_deg: pd.Series) -> dict[str, pd.Series]:
    """Encode circular wind direction in degrees into sine and cosine components."""
    radians = np.deg2rad(wind_direction_deg)
    return {
        "wind_dir_sin": pd.Series(np.sin(radians), index=wind_direction_deg.index),
        "wind_dir_cos": pd.Series(np.cos(radians), index=wind_direction_deg.index),
    }


def compute_lag_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute causal past lag features (``t0 - lag``) on the continuous timeline."""
    lag_data: dict[str, pd.Series] = {}
    for column, lags in LAG_SPEC.items():
        source = df[column]
        for lag in lags:
            lag_data[f"{column}_lag_{lag}h"] = source.shift(lag)
    return lag_data


def compute_rolling_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute causal trailing rolling statistics ending at and including ``t0``."""
    rolling_data: dict[str, pd.Series] = {}
    for column, stat, window, feature_name in ROLLING_SPEC:
        roller = df[column].rolling(window=window, min_periods=window)
        if stat == "mean":
            rolling_data[feature_name] = roller.mean()
        elif stat == "std":
            rolling_data[feature_name] = roller.std()
        elif stat == "min":
            rolling_data[feature_name] = roller.min()
        elif stat == "max":
            rolling_data[feature_name] = roller.max()
        elif stat == "sum":
            rolling_data[feature_name] = roller.sum()
        else:
            raise ValueError(f"Unsupported rolling statistic '{stat}'.")
    return rolling_data


def compute_dew_point_depression(
    temperature_c: pd.Series,
    relative_humidity_pct: pd.Series,
) -> pd.Series:
    """Compute ``T - Td`` (C) using Magnus constants with RH clipped in log only."""
    # Clip RH to [1.0, 100.0] solely inside log() to avoid log(0) / -inf near 0% RH.
    rh_safe = np.clip(relative_humidity_pct, 1.0, 100.0)
    gamma = np.log(rh_safe / 100.0) + (MAGNUS_A * temperature_c) / (MAGNUS_B + temperature_c)
    dew_point = (MAGNUS_B * gamma) / (MAGNUS_A - gamma)
    return temperature_c - dew_point


def compute_interaction_features(
    df: pd.DataFrame,
    lag_data: dict[str, pd.Series],
    rolling_data: dict[str, pd.Series],
) -> dict[str, pd.Series]:
    """Compute scientifically motivated and empirical interaction/tendency features."""
    return {
        "dew_point_depression": compute_dew_point_depression(
            df["temperature_2m"], df["relative_humidity_2m"]
        ),
        # UV attenuation gap: difference between clear-sky and all-sky CAMS UV estimates,
        # potentially influenced by both clouds and atmospheric aerosols.
        "uv_cloud_attenuation": df["uv_index_clear_sky"] - df["uv_index"],
        "pressure_change_3h": df["pressure_msl"] - lag_data["pressure_msl_lag_3h"],
        # 24-hour barometric pressure tendency (pressure at t0 minus t0 - 24h).
        "pressure_change_24h": df["pressure_msl"] - lag_data["pressure_msl_lag_24h"],
        # Arithmetic gust-minus-wind difference; preserves negative historical anomalies
        # and is not a direct measurement of turbulence or atmospheric instability.
        "wind_gust_excess": df["wind_gusts_10m"] - df["wind_speed_10m"],
        "pm25_ventilation_ratio": df["pm2_5"] / (df["wind_speed_10m"] + 1.0),
        "rh_pm25_interaction": df["relative_humidity_2m"] * df["pm2_5"],
        "pm10_wet_washout_ratio": df["pm10"] / (1.0 + rolling_data["precipitation_roll_sum_6h"]),
    }


def build_full_feature_timeline(
    df: pd.DataFrame,
    expected_records: int | None = EXPECTED_BASE_RECORDS,
) -> pd.DataFrame:
    """Compute all 91 leakage-free features on the complete chronological timeline."""
    ordered = df.copy()
    if "time" in ordered.columns and not isinstance(ordered["time"].dtype, pd.DatetimeTZDtype):
        ordered["time"] = pd.to_datetime(ordered["time"], utc=True, errors="coerce")

    ordered = ordered.sort_values("time").reset_index(drop=True)
    validate_base_dataframe(ordered, expected_records=expected_records)

    calendar_data = compute_calendar_features(ordered["time"])
    wind_data = compute_wind_circular_features(ordered["wind_direction_10m"])
    lag_data = compute_lag_features(ordered)
    rolling_data = compute_rolling_features(ordered)
    interaction_data = compute_interaction_features(ordered, lag_data, rolling_data)

    current_data = {col: ordered[col] for col in CURRENT_SCALAR_FEATURES}

    combined = {
        "origin_time": ordered["time"],
        **calendar_data,
        **current_data,
        **wind_data,
        **lag_data,
        **rolling_data,
        **interaction_data,
    }

    features_df = pd.DataFrame(combined)
    if list(features_df.columns) != FINAL_FEATURE_COLUMNS:
        raise ValueError("Generated feature columns do not match expected 92-column schema.")
    return features_df


def validate_split_feature_dataframe(
    split_df: pd.DataFrame,
    split_name: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    expected_rows: int,
    warmup_rows: int,
) -> None:
    """Validate split schema, dimensions, timestamps, warm-up NaNs, and finiteness."""
    if list(split_df.columns) != FINAL_FEATURE_COLUMNS:
        raise ValueError(f"{split_name} feature columns do not match 92-column schema.")

    if len(split_df) != expected_rows:
        raise ValueError(
            f"{split_name} expected {expected_rows} rows, got {len(split_df)}."
        )

    origins = split_df["origin_time"]
    if not isinstance(origins.dtype, pd.DatetimeTZDtype) or str(origins.dt.tz) != "UTC":
        raise ValueError(f"{split_name} origin_time must be UTC-aware datetime.")

    if origins.iloc[0] != start_ts or origins.iloc[-1] != end_ts:
        raise ValueError(
            f"{split_name} boundary mismatch: expected {start_ts}..{end_ts}, "
            f"got {origins.iloc[0]}..{origins.iloc[-1]}."
        )

    if not origins.is_monotonic_increasing or int(origins.duplicated().sum()) > 0:
        raise ValueError(f"{split_name} origin_time must be strictly increasing and unique.")

    if not (origins.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{split_name} origin_time must be continuous 1-hour UTC.")

    if "wind_direction_10m" in split_df.columns:
        raise ValueError("Raw wind_direction_10m must not be present in feature columns.")

    # Post-warmup rows must have zero NaNs; validation/test have warmup_rows=0.
    post_warmup = split_df.iloc[warmup_rows:]
    if post_warmup.isna().any().any():
        bad_cols = post_warmup.columns[post_warmup.isna().any()].tolist()
        raise ValueError(
            f"{split_name} has unexpected NaN values after warm-up in: {', '.join(bad_cols[:5])}"
        )

    # Calendar and current-origin features must never contain NaNs even during warm-up.
    always_present = ["origin_time", *CALENDAR_FEATURES, *CURRENT_ORIGIN_FEATURES]
    if split_df[always_present].isna().any().any():
        bad_cols = split_df[always_present].columns[split_df[always_present].isna().any()].tolist()
        raise ValueError(
            f"{split_name} has unexpected NaN values in non-lag features: {', '.join(bad_cols[:5])}"
        )

    # Verify all non-null feature values are finite (no +/-inf).
    numeric_values = split_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    non_null_mask = ~np.isnan(numeric_values)
    if not np.isfinite(numeric_values[non_null_mask]).all():
        raise ValueError(f"{split_name} contains non-finite (+/-inf) feature values.")


def verify_origin_alignment_with_targets(
    split_dfs: dict[str, pd.DataFrame],
    target_paths: dict[str, Path] | None = None,
) -> None:
    """Confirm each split's ``origin_time`` matches its corresponding Phase 2 target CSV."""
    paths = target_paths or get_target_paths()
    for split_name, target_path in paths.items():
        if not target_path.is_file():
            raise FileNotFoundError(
                f"Missing Phase 2 target file for '{split_name}': {target_path}"
            )
        target_origins = pd.to_datetime(
            pd.read_csv(target_path, usecols=["origin_time"])["origin_time"],
            utc=True,
        )
        feature_origins = split_dfs[split_name]["origin_time"].reset_index(drop=True)
        if not feature_origins.equals(target_origins.reset_index(drop=True)):
            raise ValueError(
                f"origin_time mismatch between features and targets for '{split_name}'."
            )


def filter_and_validate_split_features(
    full_features: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Slice complete-timeline features by origin_time and validate all splits in memory."""
    split_dfs: dict[str, pd.DataFrame] = {}

    for split_name, config in SPLIT_CONFIGS.items():
        start_ts = config["start"]
        end_ts = config["end"]
        expected_rows = int(config["expected_rows"])
        warmup_rows = int(config["warmup_rows"])

        mask = (full_features["origin_time"] >= start_ts) & (
            full_features["origin_time"] <= end_ts
        )
        split_df = (
            full_features.loc[mask]
            .sort_values("origin_time")
            .reset_index(drop=True)
            .copy()
        )

        validate_split_feature_dataframe(
            split_df=split_df,
            split_name=split_name,
            start_ts=start_ts,
            end_ts=end_ts,
            expected_rows=expected_rows,
            warmup_rows=warmup_rows,
        )
        split_dfs[split_name] = split_df

    return split_dfs


def save_feature_splits(
    split_dfs: dict[str, pd.DataFrame],
    output_paths: dict[str, Path] | None = None,
) -> dict[str, Path]:
    """Save validated feature split DataFrames to CSV without overwriting existing files."""
    paths = output_paths or get_feature_output_paths()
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
    """Orchestrate Phase 3 historical feature engineering, validation, and export."""
    try:
        output_paths = get_feature_output_paths()
        check_outputs_do_not_exist(output_paths)

        base_df = load_merged_base_utc()
        full_features = build_full_feature_timeline(base_df)
        split_dfs = filter_and_validate_split_features(full_features)
        verify_origin_alignment_with_targets(split_dfs)
        saved_paths = save_feature_splits(split_dfs, output_paths)
    except Exception as exc:
        print(f"Feature generation aborted: {exc}", file=sys.stderr)
        return 1

    print("Phase 3 historical feature datasets created successfully:")
    for split_name, path in saved_paths.items():
        df = split_dfs[split_name]
        nan_rows = int(df.isna().any(axis=1).sum())
        print(
            f"  {split_name:<10}: shape={df.shape}, rows_with_warmup_nans={nan_rows} -> {path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
