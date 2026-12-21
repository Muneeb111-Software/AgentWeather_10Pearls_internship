"""Synthetic unit tests for Phase 5 Step 2B Phase 4 model importer."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.models.config import HORIZON_FEATURE_COLUMNS  # noqa: E402
from agentweather.registry import (  # noqa: E402
    ArtifactIntegrityError,
    DuplicateVersionError,
    LocalFilesystemRegistryBackend,
    ModelFamily,
    RegistryStatus,
    SelectionRole,
    build_phase4_registry_records,
    import_phase4_models,
    make_canonical_model_name,
)


def _save_dummy_ridge(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 3.0, 5.0, 7.0])
    joblib.dump(Ridge(alpha=1.0).fit(x, y), path)


def _save_dummy_gbr(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 2))
    y = x[:, 0] + 0.5 * x[:, 1]
    joblib.dump(HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=5, random_state=42).fit(x, y), path)


def _write_synthetic_linear_pair(
    base_dir: Path,
    *,
    target: str,
    model_name: str,
    model_type: str = "Ridge",
    target_transform: str = "none",
    inverse_transform: str = "none",
    clip_min: float | None = 0.0,
) -> Path:
    model_dir = base_dir / target
    art_name = f"{model_name}.joblib"
    _save_dummy_ridge(model_dir / art_name)
    meta = {
        "target": target,
        "model_name": model_name,
        "model_type": model_type,
        "hyperparameters": {"alpha": 10.0},
        "feature_columns": list(HORIZON_FEATURE_COLUMNS),
        "n_features": len(HORIZON_FEATURE_COLUMNS),
        "horizon_feature": "horizon (1..24) + target_hour_sin_pkt + target_hour_cos_pkt (Asia/Karachi)",
        "target_transform": target_transform,
        "inverse_transform": inverse_transform,
        "post_processing": "clip >= 0.0" if clip_min is not None else "none",
        "clip_min": clip_min,
        "clip_max": None,
        "random_state": 42,
        "n_train_origins": 15816,
        "n_val_origins": 5088,
        "n_train_long_rows": 379584,
        "n_val_long_rows": 122112,
        "artifact_file": art_name,
    }
    meta_path = model_dir / f"{model_name}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def _write_synthetic_tree_single(
    base_dir: Path,
    *,
    target: str,
    model_name: str = "hist_gbr_raw",
) -> Path:
    model_dir = base_dir / target
    art_name = f"{model_name}.joblib"
    _save_dummy_gbr(model_dir / art_name)
    meta = {
        "target": target,
        "target_component": "raw",
        "model_name": model_name,
        "model_class": "HistGradientBoostingRegressor",
        "model_parameters": {"learning_rate": 0.05, "max_iter": 150, "random_state": 42},
        "feature_columns": list(HORIZON_FEATURE_COLUMNS),
        "n_features": len(HORIZON_FEATURE_COLUMNS),
        "horizon_conditioned_architecture": "94 horizon features",
        "target_transform": "none",
        "inverse_transform": "none",
        "post_processing": "none",
        "output_constraints": {"clip_min": None, "clip_max": None},
        "random_state": 42,
        "n_train_origins": 15816,
        "n_train_long_rows": 379584,
        "n_val_origins": 5088,
        "n_val_long_rows": 122112,
        "train_origin_range_utc": {
            "start": "2022-08-12T00:00:00+00:00",
            "end": "2024-05-31T23:00:00+00:00",
        },
        "validation_origin_range_utc": {
            "start": "2024-06-02T00:00:00+00:00",
            "end": "2024-12-30T23:00:00+00:00",
        },
        "package_versions": {
            "python": "3.12.10",
            "scikit_learn": "1.10.0",
            "numpy": "2.5.5",
            "pandas": "3.1.2",
            "joblib": "1.6.0",
        },
        "artifact_file": art_name,
    }
    meta_path = model_dir / f"{model_name}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def _write_synthetic_wind_composite(base_dir: Path) -> tuple[Path, Path]:
    model_dir = base_dir / "wind_direction_10m"
    _save_dummy_gbr(model_dir / "hist_gbr_sin.joblib")
    _save_dummy_gbr(model_dir / "hist_gbr_cos.joblib")
    paths = []
    for comp, art, paired in (
        ("sin", "hist_gbr_sin.joblib", "hist_gbr_cos.joblib"),
        ("cos", "hist_gbr_cos.joblib", "hist_gbr_sin.joblib"),
    ):
        meta = {
            "target": "wind_direction_10m",
            "target_component": f"{comp}(theta)",
            "model_name": f"hist_gbr_{comp}",
            "model_class": "HistGradientBoostingRegressor",
            "model_parameters": {"learning_rate": 0.05, "max_iter": 150, "random_state": 42},
            "feature_columns": list(HORIZON_FEATURE_COLUMNS),
            "n_features": len(HORIZON_FEATURE_COLUMNS),
            "horizon_conditioned_architecture": "94 horizon features",
            "target_transform": "deg_to_sin_cos",
            "inverse_transform": "atan2_mod_360",
            "post_processing": "normalize [0, 360)",
            "output_constraints": {"clip_min": None, "clip_max": None},
            "random_state": 42,
            "n_train_origins": 15816,
            "n_train_long_rows": 379584,
            "n_val_origins": 5088,
            "n_val_long_rows": 122112,
            "train_origin_range_utc": {
                "start": "2022-08-12T00:00:00+00:00",
                "end": "2024-05-31T23:00:00+00:00",
            },
            "validation_origin_range_utc": {
                "start": "2024-06-02T00:00:00+00:00",
                "end": "2024-12-30T23:00:00+00:00",
            },
            "package_versions": {"python": "3.12.10", "scikit_learn": "1.10.0"},
            "artifact_file": art,
            "paired_component_artifact": paired,
        }
        p = model_dir / f"hist_gbr_{comp}_metadata.json"
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        paths.append(p)
    return paths[0], paths[1]


def _create_synthetic_phase4_workspace(root: Path) -> None:
    """Create minimal synthetic Phase 4 workspace exercising every importer rule."""
    lin_dir = root / "models" / "phase4" / "linear"
    tree_dir = root / "models" / "phase4" / "tree"
    rep_dir = root / "reports" / "phase4"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # Linear models: 2 precipitation co-candidates + 1 reference uv ridge
    _write_synthetic_linear_pair(
        lin_dir,
        target="precipitation",
        model_name="ridge_log1p",
        model_type="TransformedTargetRegressor(Ridge)",
        target_transform="log1p",
        inverse_transform="expm1",
    )
    _write_synthetic_linear_pair(
        lin_dir,
        target="precipitation",
        model_name="ridge_raw",
        model_type="Ridge",
        target_transform="none",
        inverse_transform="none",
    )
    _write_synthetic_linear_pair(
        lin_dir,
        target="uv_index",
        model_name="ridge_raw",
        model_type="Ridge",
    )

    # Tree models: 1 single-artifact us_aqi + 1 composite wind_direction_10m
    _write_synthetic_tree_single(tree_dir, target="us_aqi", model_name="hist_gbr_raw")
    _write_synthetic_wind_composite(tree_dir)

    # Validation reports
    pd.DataFrame(
        [
            {"target": "uv_index", "model": "seasonal_naive_24h", "n_origins": 5088, "n_horizons": 24, "mae": 0.2865, "rmse": 0.8246, "r2": 0.8607},
        ]
    ).to_csv(rep_dir / "validation_baseline_overall.csv", index=False)

    pd.DataFrame(
        [
            {"target": "precipitation", "model": "ridge_log1p", "n_origins": 5088, "n_horizons": 24, "mae": 0.1695, "rmse": 0.6373, "r2": 0.0452, "wet_mae": 0.7620, "dry_mae": 0.0614, "wet_count": 18840.0, "dry_count": 103272.0},
            {"target": "precipitation", "model": "ridge_raw", "n_origins": 5088, "n_horizons": 24, "mae": 0.2025, "rmse": 0.6318, "r2": 0.0616, "wet_mae": 0.7504, "dry_mae": 0.1026, "wet_count": 18840.0, "dry_count": 103272.0},
            {"target": "uv_index", "model": "ridge_raw", "n_origins": 5088, "n_horizons": 24, "mae": 0.9502, "rmse": 1.3918, "r2": 0.6033},
        ]
    ).to_csv(rep_dir / "linear_validation_overall.csv", index=False)

    pd.DataFrame(
        [
            {"target": "us_aqi", "model": "hist_gbr_raw", "n_origins": 5088, "n_horizons": 24, "mae": 8.3803, "rmse": 12.5819, "r2": 0.8295},
            {"target": "wind_direction_10m", "model": "hist_gbr_sincos", "n_origins": 5088, "n_horizons": 24, "circular_mae_deg": 30.6860, "circular_rmse_deg": 46.3501, "non_calm_circular_mae_deg": 30.8490, "calm_circular_mae_deg": 27.1665, "calm_count": 5406.0, "non_calm_count": 116706.0},
        ]
    ).to_csv(rep_dir / "tree_validation_overall.csv", index=False)

    pd.DataFrame(
        [
            {"target": "precipitation", "family": "linear", "model": "ridge_log1p", "selection_status": "selected_co_candidate", "n_origins": 5088, "n_horizons": 24, "mae": 0.1695, "rmse": 0.6373, "r2": 0.0452, "wet_mae": 0.7620, "dry_mae": 0.0614, "wet_count": 18840.0, "dry_count": 103272.0},
            {"target": "precipitation", "family": "linear", "model": "ridge_raw", "selection_status": "selected_co_candidate", "n_origins": 5088, "n_horizons": 24, "mae": 0.2025, "rmse": 0.6318, "r2": 0.0616, "wet_mae": 0.7504, "dry_mae": 0.1026, "wet_count": 18840.0, "dry_count": 103272.0},
            {"target": "uv_index", "family": "linear", "model": "ridge_raw", "selection_status": "not_selected", "n_origins": 5088, "n_horizons": 24, "mae": 0.9502, "rmse": 1.3918, "r2": 0.6033},
            {"target": "uv_index", "family": "baseline", "model": "seasonal_naive_24h", "selection_status": "benchmark_mae_contender", "n_origins": 5088, "n_horizons": 24, "mae": 0.2865, "rmse": 0.8246, "r2": 0.8607},
            {"target": "us_aqi", "family": "tree", "model": "hist_gbr_raw", "selection_status": "selected_primary", "n_origins": 5088, "n_horizons": 24, "mae": 8.3803, "rmse": 12.5819, "r2": 0.8295},
            {"target": "wind_direction_10m", "family": "tree", "model": "hist_gbr_sincos", "selection_status": "selected_primary", "n_origins": 5088, "n_horizons": 24, "circular_mae_deg": 30.6860, "circular_rmse_deg": 46.3501, "non_calm_circular_mae_deg": 30.8490, "calm_circular_mae_deg": 27.1665, "calm_count": 5406.0, "non_calm_count": 116706.0},
        ]
    ).to_csv(rep_dir / "model_family_comparison.csv", index=False)

    # Test evaluation reports (exclude uv_index/linear/ridge_raw so test_metrics remains None for it)
    test_overall_rows = [
        {"target": "precipitation", "family": "linear", "model": "ridge_log1p", "selection_status": "selected_co_candidate", "n_origins": 8736, "n_horizons": 24, "mae": 0.2003, "rmse": 0.7509, "r2": 0.0411, "wet_mae": 0.7815, "dry_mae": 0.0762, "wet_count": 36890.0, "dry_count": 172774.0},
        {"target": "precipitation", "family": "linear", "model": "ridge_raw", "selection_status": "selected_co_candidate", "n_origins": 8736, "n_horizons": 24, "mae": 0.2417, "rmse": 0.7449, "r2": 0.0562, "wet_mae": 0.7696, "dry_mae": 0.1290, "wet_count": 36890.0, "dry_count": 172774.0},
        {"target": "uv_index", "family": "baseline", "model": "seasonal_naive_24h", "selection_status": "benchmark_mae_contender", "n_origins": 8736, "n_horizons": 24, "mae": 0.3147, "rmse": 0.8459, "r2": 0.8396},
        {"target": "us_aqi", "family": "tree", "model": "hist_gbr_raw", "selection_status": "selected_primary", "n_origins": 8736, "n_horizons": 24, "mae": 9.5544, "rmse": 14.5026, "r2": 0.7523},
        {"target": "wind_direction_10m", "family": "tree", "model": "hist_gbr_sincos", "selection_status": "selected_primary", "n_origins": 8736, "n_horizons": 24, "circular_mae_deg": 30.9254, "circular_rmse_deg": 47.0725, "non_calm_circular_mae_deg": 30.9483, "calm_circular_mae_deg": 30.6604, "calm_count": 16675.0, "non_calm_count": 192989.0},
    ]
    pd.DataFrame(test_overall_rows).to_csv(rep_dir / "test_evaluation_overall.csv", index=False)

    test_h_rows = []
    for base_row in test_overall_rows:
        for h in range(1, 25):
            test_h_rows.append(
                {
                    "target": base_row["target"],
                    "family": base_row["family"],
                    "model": base_row["model"],
                    "horizon": h,
                    "horizon_col": f"h{h:02d}",
                    "n_origins": 8736,
                }
            )
    pd.DataFrame(test_h_rows).to_csv(rep_dir / "test_evaluation_by_horizon.csv", index=False)
    (rep_dir / "candidate_selection_report.md").write_text("# Candidate Report\n", encoding="utf-8")
    (rep_dir / "final_test_evaluation_report.md").write_text("# Final Test Report\n", encoding="utf-8")


class TestPhase4ModelImporter(unittest.TestCase):
    """Verify normalization, idempotency, safety guards, and dry-run of Phase 4 importer."""

    def test_01_normalization_naming_composite_baseline_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _create_synthetic_phase4_workspace(root)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            summary = import_phase4_models(
                backend=backend,
                project_root=root,
                enforce_expected_counts=False,
            )
            # 3 linear (3 arts) + 2 tree (1 single + 1 composite = 3 arts) + 1 uv baseline (0 arts) = 6 logical; 6 artifacts
            self.assertEqual(summary.discovered_linear_count, 3)
            self.assertEqual(summary.discovered_tree_count, 2)
            self.assertEqual(summary.discovered_baseline_count, 1)
            self.assertEqual(summary.discovered_logical_count, 6)
            self.assertEqual(summary.discovered_artifact_count, 6)
            self.assertEqual(summary.registered_count, 6)

            # Every imported entry starts as CANDIDATE
            all_recs = backend.list_versions()
            self.assertEqual(len(all_recs), 6)
            self.assertTrue(all(r.status == RegistryStatus.CANDIDATE for r in all_recs))
            self.assertEqual(backend.get_active_for_target("precipitation"), [])

            # Canonical unique naming preserves source_model_name
            lin_uv = backend.get_version(
                make_canonical_model_name("uv_index", ModelFamily.LINEAR, "ridge_raw"), "1.0.0"
            )
            self.assertEqual(lin_uv.source_model_name, "ridge_raw")
            self.assertEqual(lin_uv.training_config["clip_min"], 0.0)
            self.assertEqual(lin_uv.feature_schema.n_features, 94)
            self.assertIsNotNone(lin_uv.validation_metrics)
            self.assertEqual(lin_uv.validation_metrics.split, "validation")
            # Linear UV was not evaluated on test -> test_metrics MUST remain None
            self.assertIsNone(lin_uv.test_metrics)
            self.assertIn("scikit_learn", lin_uv.package_versions)
            self.assertIsNotNone(lin_uv.training_config["train_origin_range_utc"])

            # Tree entry preserves test metrics as read_only=True
            tree_aqi = backend.get_version("us_aqi__tree__hist_gbr_raw", "1.0.0")
            self.assertEqual(tree_aqi.selection_role, SelectionRole.PRIMARY)
            self.assertIsNotNone(tree_aqi.test_metrics)
            self.assertTrue(tree_aqi.test_metrics.read_only)
            self.assertEqual(tree_aqi.test_metrics.split, "test")
            self.assertAlmostEqual(tree_aqi.test_metrics.metrics["mae"], 9.5544, places=4)
            self.assertAlmostEqual(tree_aqi.validation_metrics.metrics["mae"], 8.3803, places=4)

            # Composite wind_direction_10m groups sin + cos into 1 logical record with 2 artifacts
            wind = backend.get_version("wind_direction_10m__tree__hist_gbr_sincos", "1.0.0")
            self.assertEqual(len(wind.artifacts), 2)
            self.assertEqual({a.component for a in wind.artifacts}, {"sin", "cos"})
            bundle = backend.load_model_bundle("wind_direction_10m__tree__hist_gbr_sincos", "1.0.0")
            self.assertEqual(set(bundle.estimators.keys()), {"sin", "cos"})

            # Precipitation keeps both co-candidates
            precip = backend.list_versions(target="precipitation")
            self.assertEqual({p.source_model_name for p in precip}, {"ridge_log1p", "ridge_raw"})
            self.assertTrue(all(p.selection_role == SelectionRole.CO_CANDIDATE for p in precip))

            # Algorithmic UV baseline has zero serialized artifacts and no 94-feature ML schema
            uv_base = backend.get_version("uv_index__baseline__seasonal_naive_24h", "1.0.0")
            self.assertEqual(uv_base.artifacts, ())
            self.assertIsNone(uv_base.feature_schema)
            self.assertEqual(uv_base.selection_role, SelectionRole.BENCHMARK_MAE_CONTENDER)
            self.assertIsNotNone(uv_base.test_metrics)

    def test_02_dry_run_idempotency_and_conflict_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _create_synthetic_phase4_workspace(root)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            dry_summary = import_phase4_models(
                backend=backend,
                project_root=root,
                dry_run=True,
                enforce_expected_counts=False,
            )
            self.assertTrue(dry_summary.dry_run)
            self.assertEqual(dry_summary.registered_count, 6)
            self.assertEqual(backend.list_versions(), [])
            self.assertFalse(backend.index_path.exists())

            # First real import
            first = import_phase4_models(backend=backend, project_root=root, enforce_expected_counts=False)
            self.assertEqual(first.registered_count, 6)
            self.assertEqual(first.skipped_existing_count, 0)

            aqi_file = backend.entries_dir / "us_aqi__tree__hist_gbr_raw" / "v1.0.0.json"
            original_json = aqi_file.read_text(encoding="utf-8")

            # Second real import is strictly idempotent
            second = import_phase4_models(backend=backend, project_root=root, enforce_expected_counts=False)
            self.assertEqual(second.registered_count, 0)
            self.assertEqual(second.skipped_existing_count, 6)
            self.assertEqual(aqi_file.read_text(encoding="utf-8"), original_json)

            # Mutating source report metrics causes conflict rejection rather than silent overwrite
            lin_comp_path = root / "reports" / "phase4" / "model_family_comparison.csv"
            df = pd.read_csv(lin_comp_path)
            df.loc[df["target"] == "uv_index", "mae"] = 99.9
            df.to_csv(lin_comp_path, index=False)

            with self.assertRaises(DuplicateVersionError):
                import_phase4_models(backend=backend, project_root=root, enforce_expected_counts=False)

    def test_03_missing_artifact_missing_report_and_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _create_synthetic_phase4_workspace(root)

            # Enforcing strict Phase 4 counts catches incomplete inventory
            with self.assertRaises(Exception):
                build_phase4_registry_records(project_root=root, enforce_expected_counts=True)

            # Delete one .joblib file -> FileNotFoundError
            target_art = root / "models" / "phase4" / "linear" / "uv_index" / "ridge_raw.joblib"
            target_art.unlink()
            with self.assertRaises(FileNotFoundError):
                build_phase4_registry_records(project_root=root, enforce_expected_counts=False)

        with tempfile.TemporaryDirectory() as tmpdir2:
            root2 = Path(tmpdir2)
            _create_synthetic_phase4_workspace(root2)
            (root2 / "reports" / "phase4" / "test_evaluation_overall.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                build_phase4_registry_records(project_root=root2, enforce_expected_counts=False)

        with tempfile.TemporaryDirectory() as tmpdir3:
            root3 = Path(tmpdir3)
            _create_synthetic_phase4_workspace(root3)
            # Delete cos metadata to verify paired wind error
            (root3 / "models" / "phase4" / "tree" / "wind_direction_10m" / "hist_gbr_cos_metadata.json").unlink()
            with self.assertRaises(ArtifactIntegrityError):
                build_phase4_models = build_phase4_registry_records(project_root=root3, enforce_expected_counts=False)
                _ = build_phase4_models


if __name__ == "__main__":
    unittest.main(verbosity=2)
