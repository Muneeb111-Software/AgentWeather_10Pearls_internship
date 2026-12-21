"""Unit tests for Phase 4 Step 4 model comparison and candidate selection."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.models.compare_and_select import (
    FrozenCandidateConfig,
    build_model_family_comparison,
    build_model_horizon_comparison,
    get_frozen_candidate_configurations,
    load_validation_reports,
    render_candidate_selection_report,
    verify_frozen_candidates,
)
from agentweather.models.config import HORIZONS, TARGETS


class TestCandidateSelection(unittest.TestCase):
    """Verify comparison report construction, metric separation, and frozen artifacts."""

    def test_01_frozen_candidates_exist_and_match_metadata(self) -> None:
        candidates = get_frozen_candidate_configurations()
        self.assertEqual({c.target for c in candidates}, set(TARGETS))
        # 7 single-candidate targets + 2 precipitation co-candidates = 9 entries
        self.assertEqual(len(candidates), 9)

        verified = verify_frozen_candidates(candidates)
        self.assertEqual(len(verified), 9)
        for item in verified:
            self.assertEqual(item["n_features"], 94)
            self.assertEqual(item["n_train_origins"], 15816)
            self.assertEqual(item["n_val_origins"], 5088)
            self.assertEqual(item["random_state"], 42)
            self.assertTrue(all(sz > 0 for sz in item["artifact_sizes_bytes"]))

    def test_02_verify_frozen_candidates_rejects_missing_or_mismatched_metadata(self) -> None:
        candidates = get_frozen_candidate_configurations()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                verify_frozen_candidates(candidates, project_root=root)

            # Create files for first candidate only with corrupted target
            first = candidates[0]
            art_p = root / first.artifact_paths[0]
            meta_p = root / first.metadata_paths[0]
            art_p.parent.mkdir(parents=True, exist_ok=True)
            art_p.write_bytes(b"dummy")
            meta_p.write_text(json.dumps({"target": "wrong_target"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_frozen_candidates(candidates, project_root=root)

    def test_03_comparison_tables_respect_metric_types_and_dimensions(self) -> None:
        overall_df, horizon_raw_df = load_validation_reports()
        candidates = get_frozen_candidate_configurations()

        horizon_comp = build_model_horizon_comparison(horizon_raw_df)
        family_comp = build_model_family_comparison(overall_df, horizon_comp, candidates)

        # 18 baseline + 12 linear + 9 tree = 39 models; 39 * 24 = 936 horizon rows
        self.assertEqual(len(family_comp), 39)
        self.assertEqual(len(horizon_comp), 39 * len(HORIZONS))

        # Rain flag uses probability metrics/ranks only (never MAE/RMSE/circular)
        rain_rows = family_comp[family_comp["target"] == "rain_flag"]
        self.assertTrue(rain_rows["rank_mae"].isna().all())
        self.assertTrue(rain_rows["rank_rmse"].isna().all())
        self.assertTrue(rain_rows["rank_circular_mae"].isna().all())
        self.assertTrue(rain_rows["rank_log_loss"].notna().all())

        # Wind direction uses circular metrics/ranks only (never linear MAE/RMSE)
        wind_rows = family_comp[family_comp["target"] == "wind_direction_10m"]
        self.assertTrue(wind_rows["rank_mae"].isna().all())
        self.assertTrue(wind_rows["rank_rmse"].isna().all())
        self.assertTrue(wind_rows["rank_log_loss"].isna().all())
        self.assertTrue(wind_rows["rank_circular_mae"].notna().all())

        # Precipitation keeps wet/dry diagnostics on ML rows and records 2 co-candidates
        precip_selected = family_comp[
            (family_comp["target"] == "precipitation")
            & (family_comp["selection_status"] == "selected_co_candidate")
        ]
        self.assertEqual(set(precip_selected["model"]), {"ridge_log1p", "ridge_raw"})

    def test_04_markdown_report_contains_all_targets_and_no_test_paths(self) -> None:
        overall_df, horizon_raw_df = load_validation_reports()
        candidates = get_frozen_candidate_configurations()
        verified = verify_frozen_candidates(candidates)
        horizon_comp = build_model_horizon_comparison(horizon_raw_df)
        family_comp = build_model_family_comparison(overall_df, horizon_comp, candidates)

        md_text = render_candidate_selection_report(family_comp, horizon_comp, verified)
        for target in TARGETS:
            self.assertIn(f"`{target}`", md_text)
        for cand in candidates:
            for art in cand.artifact_paths:
                self.assertIn(art, md_text)
            for meta in cand.metadata_paths:
                self.assertIn(meta, md_text)

        # Verify module source does not reference any test CSV file paths
        src_text = Path("src/agentweather/models/compare_and_select.py").read_text(encoding="utf-8")
        self.assertNotIn("features_test_2025", src_text)
        self.assertNotIn("targets_test_2025", src_text)
        self.assertNotIn("TEST_FEATURES_PATH", src_text)
        self.assertNotIn("TEST_TARGETS_PATH", src_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
