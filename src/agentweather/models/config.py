"""Centralized configuration for AgentWeather Phase 4 modeling and baselines."""

import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.build_features import (  # noqa: E402
    BASE_REQUIRED_COLUMNS,
    FEATURE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
)
from agentweather.preprocessing.prepare_forecasting_targets import (  # noqa: E402
    FINAL_TARGET_COLUMNS,
    HORIZONS,
    TARGET_VARIABLES,
)

RANDOM_STATE = 42
PKT_TIMEZONE = ZoneInfo("Asia/Karachi")

TRAIN_RAW_ROWS = 15_984
TRAIN_WARMUP_ROWS = 168
TRAIN_USABLE_ROWS = TRAIN_RAW_ROWS - TRAIN_WARMUP_ROWS  # 15,816
VALIDATION_ROWS = 5_088
TEST_ROWS = 8_736

TRAIN_START_UTC = pd.Timestamp("2022-08-05 00:00:00", tz="UTC")
TRAIN_USABLE_START_UTC = pd.Timestamp("2022-08-12 00:00:00", tz="UTC")
TRAIN_END_UTC = pd.Timestamp("2024-05-31 23:00:00", tz="UTC")

VALIDATION_START_UTC = pd.Timestamp("2024-06-02 00:00:00", tz="UTC")
VALIDATION_END_UTC = pd.Timestamp("2024-12-30 23:00:00", tz="UTC")

TEST_START_UTC = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
TEST_END_UTC = pd.Timestamp("2025-12-30 23:00:00", tz="UTC")

# Unique observed target-hour span corresponding to TRAIN origins (t0+1 .. t0+24).
TRAIN_CLIMATOLOGY_OBS_START_UTC = pd.Timestamp("2022-08-05 01:00:00", tz="UTC")
TRAIN_CLIMATOLOGY_OBS_END_UTC = pd.Timestamp("2024-06-01 23:00:00", tz="UTC")

TARGETS = list(TARGET_VARIABLES)

REGRESSION_TARGETS = [
    "us_aqi",
    "temperature_2m",
    "precipitation",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
]
PROBABILITY_TARGET = "rain_flag"
CIRCULAR_TARGET = "wind_direction_10m"

TARGET_COLUMNS_BY_NAME: dict[str, list[str]] = {
    target: [f"{target}_h{horizon:02d}" for horizon in HORIZONS]
    for target in TARGETS
}

HORIZON_FEATURE_COLUMNS = [
    *FEATURE_COLUMNS,
    "horizon",
    "target_hour_sin_pkt",
    "target_hour_cos_pkt",
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MERGED_BASE_PATH = PROCESSED_DATA_DIR / "abbottabad_merged_base_2022-08-05_to_2025-12-31.csv"
TRAIN_FEATURES_PATH = PROCESSED_DATA_DIR / "features_train_2022-08-05_to_2024-05-31.csv"
TRAIN_TARGETS_PATH = PROCESSED_DATA_DIR / "targets_train_2022-08-05_to_2024-05-31.csv"
VALIDATION_FEATURES_PATH = PROCESSED_DATA_DIR / "features_validation_2024-06-02_to_2024-12-30.csv"
VALIDATION_TARGETS_PATH = PROCESSED_DATA_DIR / "targets_validation_2024-06-02_to_2024-12-30.csv"
TEST_FEATURES_PATH = PROCESSED_DATA_DIR / "features_test_2025-01-01_to_2025-12-30.csv"
TEST_TARGETS_PATH = PROCESSED_DATA_DIR / "targets_test_2025-01-01_to_2025-12-30.csv"

REPORTS_PHASE4_DIR = PROJECT_ROOT / "reports" / "phase4"
VALIDATION_BASELINE_OVERALL_PATH = REPORTS_PHASE4_DIR / "validation_baseline_overall.csv"
VALIDATION_BASELINE_BY_HORIZON_PATH = REPORTS_PHASE4_DIR / "validation_baseline_by_horizon.csv"
LINEAR_VALIDATION_OVERALL_PATH = REPORTS_PHASE4_DIR / "linear_validation_overall.csv"
LINEAR_VALIDATION_BY_HORIZON_PATH = REPORTS_PHASE4_DIR / "linear_validation_by_horizon.csv"
LINEAR_BASELINE_COMPARISON_PATH = REPORTS_PHASE4_DIR / "linear_baseline_comparison.csv"

TREE_VALIDATION_OVERALL_PATH = REPORTS_PHASE4_DIR / "tree_validation_overall.csv"
TREE_VALIDATION_BY_HORIZON_PATH = REPORTS_PHASE4_DIR / "tree_validation_by_horizon.csv"
TREE_BASELINE_COMPARISON_PATH = REPORTS_PHASE4_DIR / "tree_baseline_comparison.csv"

MODEL_FAMILY_COMPARISON_PATH = REPORTS_PHASE4_DIR / "model_family_comparison.csv"
MODEL_HORIZON_COMPARISON_PATH = REPORTS_PHASE4_DIR / "model_horizon_comparison.csv"
CANDIDATE_SELECTION_REPORT_PATH = REPORTS_PHASE4_DIR / "candidate_selection_report.md"

TEST_EVALUATION_OVERALL_PATH = REPORTS_PHASE4_DIR / "test_evaluation_overall.csv"
TEST_EVALUATION_BY_HORIZON_PATH = REPORTS_PHASE4_DIR / "test_evaluation_by_horizon.csv"
FINAL_TEST_EVALUATION_REPORT_PATH = REPORTS_PHASE4_DIR / "final_test_evaluation_report.md"

LINEAR_MODELS_DIR = PROJECT_ROOT / "models" / "phase4" / "linear"
TREE_MODELS_DIR = PROJECT_ROOT / "models" / "phase4" / "tree"

CALM_WIND_THRESHOLD_KMH = 1.0
