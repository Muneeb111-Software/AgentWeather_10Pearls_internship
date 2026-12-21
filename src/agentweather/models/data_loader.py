"""Leakage-safe dataset loading and validation for Phase 4 modeling and baselines.

Loads only merged base observations, training features/targets, and validation
features/targets. Never accesses test feature or target datasets.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from agentweather.models.config import (
    BASE_REQUIRED_COLUMNS,
    FEATURE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    FINAL_TARGET_COLUMNS,
    MERGED_BASE_PATH,
    TEST_END_UTC,
    TEST_FEATURES_PATH,
    TEST_ROWS,
    TEST_START_UTC,
    TEST_TARGETS_PATH,
    TRAIN_END_UTC,
    TRAIN_FEATURES_PATH,
    TRAIN_RAW_ROWS,
    TRAIN_START_UTC,
    TRAIN_TARGETS_PATH,
    TRAIN_USABLE_ROWS,
    TRAIN_USABLE_START_UTC,
    TRAIN_WARMUP_ROWS,
    VALIDATION_END_UTC,
    VALIDATION_FEATURES_PATH,
    VALIDATION_ROWS,
    VALIDATION_START_UTC,
    VALIDATION_TARGETS_PATH,
)


def _validate_utc_continuous_timestamps(
    timestamps: pd.Series,
    label: str,
    expected_start: pd.Timestamp | None = None,
    expected_end: pd.Timestamp | None = None,
) -> None:
    """Validate that ``timestamps`` are UTC-aware, unique, increasing, and 1-hour continuous."""
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype) or str(timestamps.dt.tz) != "UTC":
        raise ValueError(f"{label} timestamps must be UTC-aware, got '{timestamps.dtype}'.")

    if int(timestamps.isna().sum()) > 0:
        raise ValueError(f"{label} contains missing/invalid timestamps.")

    if not timestamps.is_monotonic_increasing or int(timestamps.duplicated().sum()) > 0:
        raise ValueError(f"{label} timestamps must be strictly increasing and unique.")

    if not (timestamps.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{label} timestamps must form continuous 1-hour intervals.")

    if expected_start is not None and timestamps.iloc[0] != expected_start:
        raise ValueError(
            f"{label} start timestamp mismatch: expected {expected_start}, got {timestamps.iloc[0]}."
        )

    if expected_end is not None and timestamps.iloc[-1] != expected_end:
        raise ValueError(
            f"{label} end timestamp mismatch: expected {expected_end}, got {timestamps.iloc[-1]}."
        )


def _validate_finite_numeric_block(df: pd.DataFrame, columns: list[str], label: str) -> None:
    """Reject any missing (NaN) or non-finite (+/-inf) values in ``columns``."""
    if df[columns].isna().any().any():
        bad_cols = df[columns].columns[df[columns].isna().any()].tolist()
        raise ValueError(f"{label} contains NaN values in column(s): {', '.join(bad_cols[:5])}")

    values = df[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite (+/-inf) values.")


def load_merged_base(path: Path = MERGED_BASE_PATH) -> pd.DataFrame:
    """Load the merged base CSV and parse ``time`` as continuous UTC-aware datetime."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing merged base CSV: {path}")

    df = pd.read_csv(path)
    if list(df.columns) != BASE_REQUIRED_COLUMNS:
        raise ValueError("Merged base CSV columns do not match expected 15-column schema.")

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    _validate_utc_continuous_timestamps(df["time"], label="Merged base")
    _validate_finite_numeric_block(
        df,
        [col for col in BASE_REQUIRED_COLUMNS if col != "time"],
        label="Merged base",
    )
    return df


def load_and_align_split(
    features_path: Path,
    targets_path: Path,
    split_name: str,
    expected_raw_rows: int,
    expected_start: pd.Timestamp,
    expected_end: pd.Timestamp,
    drop_warmup_rows: int = 0,
    expected_usable_start: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a feature/target split pair, verify alignment, and optionally drop warm-up rows."""
    if not features_path.is_file():
        raise FileNotFoundError(f"Missing {split_name} features CSV: {features_path}")
    if not targets_path.is_file():
        raise FileNotFoundError(f"Missing {split_name} targets CSV: {targets_path}")

    features_df = pd.read_csv(features_path)
    targets_df = pd.read_csv(targets_path)

    if list(features_df.columns) != FINAL_FEATURE_COLUMNS:
        raise ValueError(f"{split_name} features columns do not match expected 92-column schema.")
    if list(targets_df.columns) != FINAL_TARGET_COLUMNS:
        raise ValueError(f"{split_name} targets columns do not match expected 193-column schema.")

    if len(features_df) != expected_raw_rows or len(targets_df) != expected_raw_rows:
        raise ValueError(
            f"{split_name} expected {expected_raw_rows} rows, got "
            f"features={len(features_df)}, targets={len(targets_df)}."
        )

    features_df["origin_time"] = pd.to_datetime(features_df["origin_time"], utc=True, errors="coerce")
    targets_df["origin_time"] = pd.to_datetime(targets_df["origin_time"], utc=True, errors="coerce")

    _validate_utc_continuous_timestamps(
        features_df["origin_time"],
        label=f"{split_name} features",
        expected_start=expected_start,
        expected_end=expected_end,
    )
    _validate_utc_continuous_timestamps(
        targets_df["origin_time"],
        label=f"{split_name} targets",
        expected_start=expected_start,
        expected_end=expected_end,
    )

    if not features_df["origin_time"].equals(targets_df["origin_time"]):
        raise ValueError(f"{split_name} feature and target origin_time columns do not align.")

    if drop_warmup_rows > 0:
        if drop_warmup_rows >= len(features_df):
            raise ValueError(f"{split_name} warm-up rows ({drop_warmup_rows}) >= total rows.")
        features_df = features_df.iloc[drop_warmup_rows:].reset_index(drop=True)
        targets_df = targets_df.iloc[drop_warmup_rows:].reset_index(drop=True)

        if expected_usable_start is not None and features_df["origin_time"].iloc[0] != expected_usable_start:
            raise ValueError(
                f"{split_name} post-warmup start mismatch: expected {expected_usable_start}, "
                f"got {features_df['origin_time'].iloc[0]}."
            )

        if not features_df["origin_time"].equals(targets_df["origin_time"]):
            raise ValueError(f"{split_name} post-warmup origin_time alignment failed.")

    _validate_finite_numeric_block(features_df, FEATURE_COLUMNS, label=f"{split_name} features")
    target_cols = [col for col in FINAL_TARGET_COLUMNS if col != "origin_time"]
    _validate_finite_numeric_block(targets_df, target_cols, label=f"{split_name} targets")

    return features_df, targets_df


def load_train_and_validation_data(
    train_features_path: Path = TRAIN_FEATURES_PATH,
    train_targets_path: Path = TRAIN_TARGETS_PATH,
    val_features_path: Path = VALIDATION_FEATURES_PATH,
    val_targets_path: Path = VALIDATION_TARGETS_PATH,
    merged_base_path: Path = MERGED_BASE_PATH,
) -> dict[str, pd.DataFrame]:
    """Load validated train (warm-up removed), validation, and merged base DataFrames."""
    x_train, y_train = load_and_align_split(
        features_path=train_features_path,
        targets_path=train_targets_path,
        split_name="train",
        expected_raw_rows=TRAIN_RAW_ROWS,
        expected_start=TRAIN_START_UTC,
        expected_end=TRAIN_END_UTC,
        drop_warmup_rows=TRAIN_WARMUP_ROWS,
        expected_usable_start=TRAIN_USABLE_START_UTC,
    )
    if len(x_train) != TRAIN_USABLE_ROWS:
        raise ValueError(f"Expected {TRAIN_USABLE_ROWS} usable train rows, got {len(x_train)}.")

    x_val, y_val = load_and_align_split(
        features_path=val_features_path,
        targets_path=val_targets_path,
        split_name="validation",
        expected_raw_rows=VALIDATION_ROWS,
        expected_start=VALIDATION_START_UTC,
        expected_end=VALIDATION_END_UTC,
        drop_warmup_rows=0,
    )
    if len(x_val) != VALIDATION_ROWS:
        raise ValueError(f"Expected {VALIDATION_ROWS} validation rows, got {len(x_val)}.")

    base_df = load_merged_base(merged_base_path)

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_val": x_val,
        "y_val": y_val,
        "base_df": base_df,
    }


def load_test_evaluation_data(
    test_features_path: Path = TEST_FEATURES_PATH,
    test_targets_path: Path = TEST_TARGETS_PATH,
    merged_base_path: Path = MERGED_BASE_PATH,
) -> dict[str, pd.DataFrame]:
    """Load and validate the held-out Test split for one-time Step 5 evaluation."""
    x_test, y_test = load_and_align_split(
        features_path=test_features_path,
        targets_path=test_targets_path,
        split_name="test",
        expected_raw_rows=TEST_ROWS,
        expected_start=TEST_START_UTC,
        expected_end=TEST_END_UTC,
        drop_warmup_rows=0,
    )
    if len(x_test) != TEST_ROWS:
        raise ValueError(f"Expected {TEST_ROWS} test rows, got {len(x_test)}.")

    base_df = load_merged_base(merged_base_path)
    return {
        "X_test": x_test,
        "y_test": y_test,
        "base_df": base_df,
    }
