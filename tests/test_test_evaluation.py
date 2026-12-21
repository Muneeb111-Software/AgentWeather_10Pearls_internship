"""Unit tests for Phase 4 Step 5 test evaluation logic using synthetic data only."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.build_features import build_full_feature_timeline
from agentweather.models.compare_and_select import get_frozen_candidate_configurations
from agentweather.models.config import HORIZON_FEATURE_COLUMNS, HORIZONS, TRAIN_WARMUP_ROWS
from agentweather.models.evaluate_test import (
    recover_runtime_spec_from_metadata,
    render_final_test_report,
    run_test_evaluation,
)
from agentweather.models.train_linear import (
    LinearModelSpec,
    _save_model_and_metadata as save_linear,
    train_and_evaluate_linear_models,
)
from agentweather.models.train_tree import train_and_evaluate_tree_models
from agentweather.preprocessing.prepare_forecasting_targets import build_full_horizon_targets
from tests.test_models import make_synthetic_base
from tests.test_tree_models import FAST_TEST_PARAMS


def make_synthetic_train_val_test(
    n_train_raw: int = 220,
    n_val: int = 36,
    n_test: int = 36,
) -> dict[str, pd.DataFrame]:
    """Create synthetic disjoint Train/Validation/Test splits starting after 2025-01-01."""
    total_periods = n_train_raw + 24 + n_val + 24 + n_test + 48
    base = make_synthetic_base(start="2024-06-01 00:00:00", periods=total_periods)

    # Shift timestamps forward so test origins strictly follow VALIDATION_END_UTC (2024-12-30)
    # Use a synthetic timeline centered on late 2024 -> 2025
    shift_hours = int((pd.Timestamp("2024-12-20 00:00", tz="UTC") - base["time"].iloc[0]).total_seconds() // 3600)
    base["time"] = base["time"] + pd.Timedelta(hours=shift_hours)

    full_feat = build_full_feature_timeline(base, expected_records=total_periods)
    full_tgt = build_full_horizon_targets(base, expected_records=total_periods)

    x_train = full_feat.iloc[TRAIN_WARMUP_ROWS:n_train_raw].reset_index(drop=True)
    y_train = full_tgt.iloc[TRAIN_WARMUP_ROWS:n_train_raw].reset_index(drop=True)

    val_start = n_train_raw + 24
    val_end = val_start + n_val
    x_val = full_feat.iloc[val_start:val_end].reset_index(drop=True)
    y_val = full_tgt.iloc[val_start:val_end].reset_index(drop=True)

    test_start = val_end + 24
    test_end = test_start + n_test
    x_test = full_feat.iloc[test_start:test_end].reset_index(drop=True)
    y_test = full_tgt.iloc[test_start:test_end].reset_index(drop=True)

    for h in HORIZONS:
        col = f"rain_flag_h{h:02d}"
        y_train[col] = y_train[col].astype("int64")
        y_val[col] = y_val[col].astype("int64")
        y_test[col] = y_test[col].astype("int64")

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_val": x_val,
        "y_val": y_val,
        "X_test": x_test,
        "y_test": y_test,
        "base_df": base,
    }


class TestFinalEvaluation(unittest.TestCase):
    """Verify Step 5 metadata recovery, test evaluation pipeline, and safety guards."""

    def test_01_recover_runtime_spec_handles_linear_and_tree_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            lin_meta = tmp / "lin_meta.json"
            lin_meta.write_text(
                json.dumps(
                    {
                        "target": "precipitation",
                        "feature_columns": HORIZON_FEATURE_COLUMNS,
                        "target_transform": "log1p",
                        "inverse_transform": "expm1",
                        "post_processing": "clip >= 0.0",
                        "clip_min": 0.0,
                        "clip_max": None,
                        "artifact_file": "ridge_log1p.joblib",
                    }
                ),
                encoding="utf-8",
            )
            tree_meta = tmp / "tree_meta.json"
            tree_meta.write_text(
                json.dumps(
                    {
                        "target": "relative_humidity_2m",
                        "feature_columns": HORIZON_FEATURE_COLUMNS,
                        "target_transform": "none",
                        "inverse_transform": "none",
                        "post_processing": "clip [0.0, 100.0]",
                        "output_constraints": {"clip_min": 0.0, "clip_max": 100.0},
                        "artifact_file": "hist_gbr_raw.joblib",
                    }
                ),
                encoding="utf-8",
            )

            lin_spec = recover_runtime_spec_from_metadata(lin_meta)
            self.assertEqual(lin_spec["target_transform"], "log1p")
            self.assertEqual(lin_spec["clip_min"], 0.0)
            self.assertIsNone(lin_spec["clip_max"])

            tree_spec = recover_runtime_spec_from_metadata(tree_meta)
            self.assertEqual(tree_spec["clip_min"], 0.0)
            self.assertEqual(tree_spec["clip_max"], 100.0)

            bad_meta = tmp / "bad_meta.json"
            bad_meta.write_text(
                json.dumps({"target": "us_aqi", "feature_columns": HORIZON_FEATURE_COLUMNS[:-1]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                recover_runtime_spec_from_metadata(bad_meta)

    def test_02_synthetic_end_to_end_evaluation_and_report_rendering(self) -> None:
        splits = make_synthetic_train_val_test()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            lin_dir = root / "models" / "phase4" / "linear"
            tree_dir = root / "models" / "phase4" / "tree"

            lin_overall, lin_h, _ = train_and_evaluate_linear_models(splits, models_dir=lin_dir)
            tree_overall, tree_h, _ = train_and_evaluate_tree_models(
                splits, models_dir=tree_dir, hyperparameters=FAST_TEST_PARAMS
            )

            lin_overall["family"] = "linear"
            tree_overall["family"] = "tree"
            lin_h["family"] = "linear"
            tree_h["family"] = "tree"

            # Add synthetic UV benchmark row matching seasonal_naive_24h schema
            uv_bench_o = tree_overall[tree_overall["target"] == "uv_index"].copy()
            uv_bench_o["family"] = "baseline"
            uv_bench_o["model"] = "seasonal_naive_24h"
            uv_bench_h = tree_h[tree_h["target"] == "uv_index"].copy()
            uv_bench_h["family"] = "baseline"
            uv_bench_h["model"] = "seasonal_naive_24h"

            family_comp = pd.concat([lin_overall, tree_overall, uv_bench_o], ignore_index=True, sort=False)
            horizon_comp = pd.concat([lin_h, tree_h, uv_bench_h], ignore_index=True, sort=False)

            candidates = get_frozen_candidate_configurations()
            overall_df, by_h_df, verified = run_test_evaluation(
                data={"X_test": splits["X_test"], "y_test": splits["y_test"], "base_df": splits["base_df"]},
                family_comp_df=family_comp,
                horizon_comp_df=horizon_comp,
                candidates=candidates,
                project_root=root,
            )

            # 9 frozen candidate entries + 1 seasonal_naive_24h UV benchmark = 10 rows
            self.assertEqual(len(overall_df), 10)
            self.assertEqual(len(by_h_df), 10 * len(HORIZONS))
            self.assertEqual(len(verified), 9)

            # Output constraints verified
            precip_rows = overall_df[overall_df["target"] == "precipitation"]
            self.assertEqual(set(precip_rows["model"]), {"ridge_raw", "ridge_log1p"})
            self.assertTrue(precip_rows["val_mae"].notna().all())
            self.assertTrue(precip_rows["delta_mae"].notna().all())

            report_md = render_final_test_report(overall_df, by_h_df, verified)
            self.assertIn("Final Test Evaluation Report", report_md)
            self.assertIn("seasonal_naive_24h", report_md)
            self.assertIn("ridge_log1p", report_md)

    def test_03_rejects_overlapping_test_origins(self) -> None:
        splits = make_synthetic_train_val_test()
        # Force X_test origin_time back into 2024 training/validation window
        bad_test = splits["X_test"].copy()
        bad_test["origin_time"] = bad_test["origin_time"] - pd.Timedelta(days=200)
        bad_y = splits["y_test"].copy()
        bad_y["origin_time"] = bad_test["origin_time"]

        with self.assertRaises(ValueError):
            run_test_evaluation(
                data={"X_test": bad_test, "y_test": bad_y, "base_df": splits["base_df"]},
                family_comp_df=pd.DataFrame(columns=["target", "family", "model"]),
                horizon_comp_df=pd.DataFrame(columns=["target", "family", "model", "horizon"]),
                candidates=get_frozen_candidate_configurations(),
                project_root=Path.cwd(),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
