"""Isolated synthetic unit tests for LocalFilesystemRegistryBackend."""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.registry import (  # noqa: E402
    ArtifactIntegrityError,
    ArtifactRecord,
    DuplicateVersionError,
    EvaluationMetricsRecord,
    FeatureSchemaSpec,
    LineageRecord,
    LocalFilesystemRegistryBackend,
    ModelFamily,
    ModelNotFoundError,
    ModelVersionRecord,
    RegistryStatus,
    RegistryValidationError,
    SelectionRole,
    build_artifact_record,
)


def _fit_and_save_dummy_ridge(path: Path, slope: float = 2.0) -> Ridge:
    """Fit a tiny synthetic Ridge estimator on synthetic data and dump via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = slope * x.ravel() + 1.0
    est = Ridge(alpha=1.0).fit(x, y)
    joblib.dump(est, path)
    return est


def _make_feature_schema(n: int = 3) -> FeatureSchemaSpec:
    return FeatureSchemaSpec(
        n_features=n,
        feature_columns=tuple(f"synthetic_f{i}" for i in range(n)),
        origin_time_timezone="UTC",
        target_time_timezone="Asia/Karachi",
        horizon_min=1,
        horizon_max=24,
    )


class TestLocalFilesystemRegistryBackend(unittest.TestCase):
    """Verify persistence, integrity, path safety, and governance of local registry."""

    def test_01_empty_registry_initialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = LocalFilesystemRegistryBackend(
                registry_dir=root / "models" / "registry",
                project_root=root,
            )
            self.assertEqual(backend.list_versions(), [])
            self.assertEqual(backend.get_active_for_target("us_aqi"), [])
            with self.assertRaises(ModelNotFoundError):
                backend.get_version("missing_model", "1.0.0")

    def test_02_register_retrieve_atomic_persistence_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            reg_dir = root / "models" / "registry"
            art_file = root / "synthetic_artifacts" / "us_aqi_ridge.joblib"
            orig_est = _fit_and_save_dummy_ridge(art_file, slope=3.0)

            art_rec = build_artifact_record(art_file, component="primary", project_root=root)
            val_metrics = EvaluationMetricsRecord(
                split="validation",
                metrics={"mae": 10.5, "rmse": 14.2, "r2": 0.72},
                n_origins=100,
                n_horizons=24,
            )
            test_metrics = EvaluationMetricsRecord(
                split="test",
                metrics={"mae": 11.1, "rmse": 15.0, "r2": 0.70},
                n_origins=200,
                n_horizons=24,
                origin_range_utc=(
                    datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2025, 12, 30, 23, 0, tzinfo=timezone.utc),
                ),
            )
            record = ModelVersionRecord(
                model_name="us_aqi__linear__ridge_raw",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.LINEAR,
                estimator_type="Ridge",
                artifacts=(art_rec,),
                metadata_paths=("synthetic_artifacts/us_aqi_metadata.json",),
                training_config={"alpha": 10.0, "random_state": 42},
                feature_schema=_make_feature_schema(3),
                validation_metrics=val_metrics,
                test_metrics=test_metrics,
                package_versions={"scikit_learn": "1.10.0"},
                lineage=LineageRecord(source_commit="abc123", source_phase="phase4"),
                status=RegistryStatus.CANDIDATE,
                selection_role=SelectionRole.PRIMARY,
                source_model_name="ridge_raw",
                description="Synthetic AQI model",
            )

            backend_1 = LocalFilesystemRegistryBackend(registry_dir=reg_dir, project_root=root)
            backend_1.register_version(record)

            # No leftover .tmp files
            tmp_files = list(reg_dir.rglob("*.tmp"))
            self.assertEqual(tmp_files, [])
            self.assertTrue(backend_1.index_path.is_file())

            # Reload from fresh backend instance even when CWD differs from project_root
            orig_cwd = os.getcwd()
            try:
                os.chdir(root.parent)
                backend_2 = LocalFilesystemRegistryBackend(registry_dir=reg_dir, project_root=root)
                loaded = backend_2.get_version("us_aqi__linear__ridge_raw", "1.0.0")
                self.assertEqual(loaded.to_dict(), record.to_dict())
                self.assertTrue(backend_2.verify_artifacts("us_aqi__linear__ridge_raw", "1.0.0"))
                bundle = backend_2.load_model_bundle("us_aqi__linear__ridge_raw", "1.0.0")
                pred = bundle.estimators["primary"].predict(np.array([[2.0]]))
                expected = orig_est.predict(np.array([[2.0]]))
                self.assertAlmostEqual(float(pred[0]), float(expected[0]), places=12)
            finally:
                os.chdir(orig_cwd)

    def test_03_duplicate_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            art_file = root / "arts" / "temp.joblib"
            _fit_and_save_dummy_ridge(art_file)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            rec = ModelVersionRecord(
                model_name="temperature_2m__tree__hist_gbr_raw",
                version="1.0.0",
                target="temperature_2m",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(build_artifact_record(art_file, project_root=root),),
            )
            backend.register_version(rec)
            with self.assertRaises(DuplicateVersionError):
                backend.register_version(rec)

    def test_04_all_list_filters_and_invalid_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            art1 = root / "arts" / "m1.joblib"
            art2 = root / "arts" / "m2.joblib"
            _fit_and_save_dummy_ridge(art1)
            _fit_and_save_dummy_ridge(art2)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            rec_aqi = ModelVersionRecord(
                model_name="us_aqi__tree__hist_gbr_raw",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(build_artifact_record(art1, project_root=root),),
                status=RegistryStatus.CANDIDATE,
                selection_role=SelectionRole.PRIMARY,
            )
            rec_precip = ModelVersionRecord(
                model_name="precipitation__linear__ridge_log1p",
                version="1.0.0",
                target="precipitation",
                model_family=ModelFamily.LINEAR,
                estimator_type="TransformedTargetRegressor(Ridge)",
                artifacts=(build_artifact_record(art2, project_root=root),),
                status=RegistryStatus.CANDIDATE,
                selection_role=SelectionRole.CO_CANDIDATE,
            )
            rec_uv_base = ModelVersionRecord(
                model_name="uv_index__baseline__seasonal_naive_24h",
                version="1.0.0",
                target="uv_index",
                model_family=ModelFamily.BASELINE,
                estimator_type="SeasonalNaive24h",
                artifacts=(),
                status=RegistryStatus.CANDIDATE,
                selection_role=SelectionRole.BENCHMARK_MAE_CONTENDER,
            )
            for r in (rec_aqi, rec_precip, rec_uv_base):
                backend.register_version(r)

            backend.promote_version("us_aqi__tree__hist_gbr_raw", "1.0.0", reason="Approve AQI")

            self.assertEqual(len(backend.list_versions()), 3)
            self.assertEqual(len(backend.list_versions(target="precipitation")), 1)
            self.assertEqual(
                backend.list_versions(model_name="uv_index__baseline__seasonal_naive_24h")[0].target,
                "uv_index",
            )
            self.assertEqual(len(backend.list_versions(model_family=ModelFamily.LINEAR)), 1)
            self.assertEqual(len(backend.list_versions(status=RegistryStatus.APPROVED)), 1)
            self.assertEqual(len(backend.list_versions(selection_role=SelectionRole.CO_CANDIDATE)), 1)

            with self.assertRaises(RegistryValidationError):
                backend.list_versions(target="invalid_target")
            with self.assertRaises(RegistryValidationError):
                backend.list_versions(status="invalid_status")

    def test_05_promotion_archiving_and_multiple_precipitation_co_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            art_log = root / "arts" / "ridge_log1p.joblib"
            art_raw = root / "arts" / "ridge_raw.joblib"
            _fit_and_save_dummy_ridge(art_log, slope=1.5)
            _fit_and_save_dummy_ridge(art_raw, slope=2.5)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            test_metrics = EvaluationMetricsRecord(
                split="test",
                metrics={"mae": 0.20, "rmse": 0.75, "r2": 0.04},
                n_origins=8736,
                n_horizons=24,
            )
            r_log = ModelVersionRecord(
                model_name="precipitation__linear__ridge_log1p",
                version="1.0.0",
                target="precipitation",
                model_family=ModelFamily.LINEAR,
                estimator_type="TransformedTargetRegressor(Ridge)",
                artifacts=(build_artifact_record(art_log, project_root=root),),
                test_metrics=test_metrics,
                selection_role=SelectionRole.CO_CANDIDATE,
            )
            r_raw = ModelVersionRecord(
                model_name="precipitation__linear__ridge_raw",
                version="1.0.0",
                target="precipitation",
                model_family=ModelFamily.LINEAR,
                estimator_type="Ridge",
                artifacts=(build_artifact_record(art_raw, project_root=root),),
                selection_role=SelectionRole.CO_CANDIDATE,
            )
            backend.register_version(r_log)
            backend.register_version(r_raw)

            # No automatic promotion
            self.assertEqual(backend.get_active_for_target("precipitation"), [])

            # Promoting ridge_log1p must NOT auto-archive sibling ridge_raw
            promoted_log = backend.promote_version(
                "precipitation__linear__ridge_log1p", "1.0.0", reason="DryMAE winner"
            )
            self.assertEqual(promoted_log.status, RegistryStatus.APPROVED)
            self.assertEqual(len(promoted_log.lineage.status_history), 1)
            self.assertEqual(promoted_log.test_metrics, test_metrics)
            self.assertEqual(
                backend.get_version("precipitation__linear__ridge_raw", "1.0.0").status,
                RegistryStatus.CANDIDATE,
            )

            # Explicitly promote second co-candidate
            backend.promote_version(
                "precipitation__linear__ridge_raw", "1.0.0", reason="WetMAE/RMSE winner"
            )
            active_both = backend.get_active_for_target("precipitation", include_co_candidates=True)
            self.assertEqual(len(active_both), 2)
            self.assertEqual(
                backend.get_active_for_target("precipitation", include_co_candidates=False), []
            )

            # Explicitly archive ridge_raw while preserving ridge_log1p active and test_metrics
            archived = backend.archive_version(
                "precipitation__linear__ridge_raw", "1.0.0", reason="Explicit archive"
            )
            self.assertEqual(archived.status, RegistryStatus.ARCHIVED)
            self.assertEqual(len(backend.get_active_for_target("precipitation")), 1)
            self.assertEqual(
                backend.get_version("precipitation__linear__ridge_log1p", "1.0.0").test_metrics,
                test_metrics,
            )

    def test_06_sha256_size_missing_and_corrupted_artifact_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            art_file = root / "arts" / "model.joblib"
            _fit_and_save_dummy_ridge(art_file)
            art_rec = build_artifact_record(art_file, project_root=root)

            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            # Registered record with intentionally wrong SHA-256 of same file size
            bad_sha = ("f" if art_rec.sha256[0] != "f" else "0") + art_rec.sha256[1:]
            rec_bad_sha = ModelVersionRecord(
                model_name="bad_sha_model",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(
                    ArtifactRecord(
                        artifact_path=art_rec.artifact_path,
                        component="primary",
                        sha256=bad_sha,
                        size_bytes=art_rec.size_bytes,
                    ),
                ),
            )
            backend.register_version(rec_bad_sha)
            with self.assertRaises(ArtifactIntegrityError):
                backend.verify_artifacts("bad_sha_model", "1.0.0")
            with self.assertRaises(ArtifactIntegrityError):
                backend.load_model_bundle("bad_sha_model", "1.0.0", verify_checksums=True)

            # Registered record with good checksum, then mutate file size on disk
            rec_good = ModelVersionRecord(
                model_name="good_model",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(art_rec,),
            )
            backend.register_version(rec_good)
            self.assertTrue(backend.verify_artifacts("good_model", "1.0.0"))

            # Corrupted content + altered size
            art_file.write_bytes(b"corrupted-not-joblib-bytes-extra-length")
            with self.assertRaises(ArtifactIntegrityError):
                backend.verify_artifacts("good_model", "1.0.0")
            with self.assertRaises(ArtifactIntegrityError):
                backend.load_model_bundle("good_model", "1.0.0")

            # Missing artifact file
            art_file.unlink()
            with self.assertRaises(FileNotFoundError):
                backend.verify_artifacts("good_model", "1.0.0")
            with self.assertRaises(FileNotFoundError):
                backend.load_model_bundle("good_model", "1.0.0", verify_checksums=False)

    def test_07_composite_sincos_and_zero_artifact_baseline_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sin_file = root / "arts" / "wind_sin.joblib"
            cos_file = root / "arts" / "wind_cos.joblib"
            sin_orig = _fit_and_save_dummy_ridge(sin_file, slope=0.5)
            cos_orig = _fit_and_save_dummy_ridge(cos_file, slope=-0.5)

            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)
            wind_rec = ModelVersionRecord(
                model_name="wind_direction_10m__tree__hist_gbr_sincos",
                version="1.0.0",
                target="wind_direction_10m",
                model_family=ModelFamily.TREE,
                estimator_type="2x HistGradientBoostingRegressor (sin, cos)",
                artifacts=(
                    build_artifact_record(sin_file, component="sin", project_root=root),
                    build_artifact_record(cos_file, component="cos", project_root=root),
                ),
            )
            uv_base = ModelVersionRecord(
                model_name="uv_index__baseline__seasonal_naive_24h",
                version="1.0.0",
                target="uv_index",
                model_family=ModelFamily.BASELINE,
                estimator_type="SeasonalNaive24h",
                artifacts=(),
                feature_schema=None,
            )
            backend.register_version(wind_rec)
            backend.register_version(uv_base)

            wind_bundle = backend.load_model_bundle("wind_direction_10m__tree__hist_gbr_sincos", "1.0.0")
            self.assertEqual(set(wind_bundle.estimators.keys()), {"sin", "cos"})
            self.assertAlmostEqual(
                float(wind_bundle.estimators["sin"].predict(np.array([[2.0]]))[0]),
                float(sin_orig.predict(np.array([[2.0]]))[0]),
                places=12,
            )
            self.assertAlmostEqual(
                float(wind_bundle.estimators["cos"].predict(np.array([[2.0]]))[0]),
                float(cos_orig.predict(np.array([[2.0]]))[0]),
                places=12,
            )

            self.assertTrue(backend.verify_artifacts("uv_index__baseline__seasonal_naive_24h", "1.0.0"))
            uv_bundle = backend.load_model_bundle("uv_index__baseline__seasonal_naive_24h", "1.0.0")
            self.assertEqual(uv_bundle.estimators, {})

    def test_08_path_traversal_and_unsafe_name_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "proj"
            root.mkdir()
            outside_file = Path(tmpdir) / "outside.joblib"
            _fit_and_save_dummy_ridge(outside_file)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            for bad_path in ("../outside.joblib", "a/../../outside.joblib", str(outside_file)):
                bad_rec = ModelVersionRecord(
                    model_name="safe_name",
                    version="1.0.0",
                    target="us_aqi",
                    model_family=ModelFamily.LINEAR,
                    estimator_type="Ridge",
                    artifacts=(
                        ArtifactRecord(
                            artifact_path=bad_path,
                            component="primary",
                            sha256="a" * 64,
                            size_bytes=100,
                        ),
                    ),
                )
                with self.assertRaises(ArtifactIntegrityError):
                    backend.register_version(bad_rec)

            # Unsafe model_name attempting directory escape
            valid_inside = root / "arts" / "ok.joblib"
            _fit_and_save_dummy_ridge(valid_inside)
            art_ok = build_artifact_record(valid_inside, project_root=root)
            for bad_name in ("../escape", "sub/dir", "bad..name"):
                bad_name_rec = ModelVersionRecord(
                    model_name=bad_name,
                    version="1.0.0",
                    target="us_aqi",
                    model_family=ModelFamily.LINEAR,
                    estimator_type="Ridge",
                    artifacts=(art_ok,),
                )
                with self.assertRaises(RegistryValidationError):
                    backend.register_version(bad_name_rec)

    def test_09_malformed_registry_json_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            reg_dir = root / "reg"
            art_file = root / "arts" / "m.joblib"
            _fit_and_save_dummy_ridge(art_file)
            backend = LocalFilesystemRegistryBackend(registry_dir=reg_dir, project_root=root)

            rec = ModelVersionRecord(
                model_name="us_aqi__tree__hist_gbr_raw",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(build_artifact_record(art_file, project_root=root),),
            )
            backend.register_version(rec)

            # Malformed index JSON raises RegistryValidationError cleanly
            orig_index = backend.index_path.read_text(encoding="utf-8")
            backend.index_path.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(RegistryValidationError):
                backend.list_versions()

            # Restore index and corrupt individual entry JSON
            backend.index_path.write_text(orig_index, encoding="utf-8")
            entry_file = backend.entries_dir / "us_aqi__tree__hist_gbr_raw" / "v1.0.0.json"
            entry_file.write_text(json.dumps({"unexpected": "schema"}), encoding="utf-8")
            with self.assertRaises(RegistryValidationError):
                backend.get_version("us_aqi__tree__hist_gbr_raw", "1.0.0")
            with self.assertRaises(RegistryValidationError):
                backend.list_versions()


if __name__ == "__main__":
    unittest.main(verbosity=2)
