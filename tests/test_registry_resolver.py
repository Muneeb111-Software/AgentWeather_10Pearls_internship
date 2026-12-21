"""Synthetic unit tests for Phase 5 Step 3 backend-independent RuntimeModelResolver."""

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

from agentweather.models.config import HORIZON_FEATURE_COLUMNS  # noqa: E402
from agentweather.registry import (  # noqa: E402
    AmbiguousApprovedModelError,
    ArtifactRecord,
    EvaluationMetricsRecord,
    FeatureSchemaSpec,
    LoadedModelBundle,
    LocalFilesystemRegistryBackend,
    ModelFamily,
    ModelNotFoundError,
    ModelRegistryBackend,
    ModelVersionRecord,
    NoApprovedModelError,
    RegistryStatus,
    RegistryValidationError,
    RuntimeModelResolver,
    SelectionRole,
    build_artifact_record,
)
from tests.test_registry import _InMemoryRegistryStub  # noqa: E402


def _save_dummy_ridge(path: Path, slope: float = 2.0) -> Ridge:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = slope * x.ravel() + 1.0
    est = Ridge(alpha=1.0).fit(x, y)
    joblib.dump(est, path)
    return est


def _make_94_feature_schema() -> FeatureSchemaSpec:
    return FeatureSchemaSpec(
        n_features=len(HORIZON_FEATURE_COLUMNS),
        feature_columns=tuple(HORIZON_FEATURE_COLUMNS),
        origin_time_timezone="UTC",
        target_time_timezone="Asia/Karachi",
        horizon_min=1,
        horizon_max=24,
    )


class _FaultyCandidateReturningBackend(ModelRegistryBackend):
    """Test double that mistakenly returns a CANDIDATE from get_active_for_target."""

    def __init__(self, rec: ModelVersionRecord) -> None:
        self._rec = rec

    def register_version(self, record: ModelVersionRecord) -> ModelVersionRecord:
        raise NotImplementedError

    def get_version(self, model_name: str, version: str) -> ModelVersionRecord:
        return self._rec

    def list_versions(self, **kwargs) -> list[ModelVersionRecord]:
        return [self._rec]

    def get_active_for_target(
        self, target: str, *, include_co_candidates: bool = True
    ) -> list[ModelVersionRecord]:
        return [self._rec]

    def promote_version(self, model_name: str, version: str, *, reason: str | None = None) -> ModelVersionRecord:
        raise NotImplementedError

    def archive_version(self, model_name: str, version: str, *, reason: str | None = None) -> ModelVersionRecord:
        raise NotImplementedError

    def verify_artifacts(self, model_name: str, version: str) -> bool:
        return True

    def load_model_bundle(
        self, model_name: str, version: str, *, verify_checksums: bool = True
    ) -> LoadedModelBundle:
        return LoadedModelBundle(record=self._rec, estimators={"primary": object()})


class TestRuntimeModelResolver(unittest.TestCase):
    """Verify strict approved-only production resolution, ambiguity errors, and backend DI."""

    def test_01_constructor_requires_registry_backend(self) -> None:
        with self.assertRaises(TypeError):
            RuntimeModelResolver(backend="not_a_backend")  # type: ignore[arg-type]

    def test_02_single_approved_model_resolves_with_94_feature_schema_and_readonly_test_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            art = root / "arts" / "aqi.joblib"
            fitted = _save_dummy_ridge(art, slope=4.0)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            schema_94 = _make_94_feature_schema()
            val_metrics = EvaluationMetricsRecord(split="validation", metrics={"mae": 8.4, "rmse": 12.5, "r2": 0.83})
            test_metrics = EvaluationMetricsRecord(
                split="test",
                metrics={"mae": 9.5, "rmse": 14.5, "r2": 0.75},
                n_origins=8736,
                n_horizons=24,
                origin_range_utc=(
                    datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2025, 12, 30, 23, 0, tzinfo=timezone.utc),
                ),
            )
            rec = ModelVersionRecord(
                model_name="us_aqi__tree__hist_gbr_raw",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(build_artifact_record(art, component="primary", project_root=root),),
                training_config={"target_transform": "none", "clip_min": None},
                feature_schema=schema_94,
                validation_metrics=val_metrics,
                test_metrics=test_metrics,
                selection_role=SelectionRole.PRIMARY,
            )
            backend.register_version(rec)
            backend.promote_version("us_aqi__tree__hist_gbr_raw", "1.0.0", reason="Approve AQI")

            resolver = RuntimeModelResolver(backend=backend)
            readiness = resolver.inspect_target_readiness("us_aqi")
            self.assertEqual(readiness["readiness"], "ready")
            self.assertEqual(readiness["approved_count"], 1)

            resolved = resolver.resolve("us_aqi")
            self.assertEqual(resolved.model_name, "us_aqi__tree__hist_gbr_raw")
            self.assertEqual(resolved.version, "1.0.0")
            self.assertFalse(resolved.is_composite_wind)
            self.assertFalse(resolved.is_algorithmic_baseline)
            self.assertEqual(resolved.feature_schema, schema_94)
            self.assertEqual(list(resolved.feature_schema.feature_columns), HORIZON_FEATURE_COLUMNS)
            self.assertIsNotNone(resolved.test_metrics)
            self.assertTrue(resolved.test_metrics.read_only)

            est = resolved.get_estimator("primary")
            np.testing.assert_allclose(est.predict(np.array([[2.0]])), fitted.predict(np.array([[2.0]])))
            summary = resolved.to_summary()
            self.assertEqual(summary["status"], "approved")
            self.assertEqual(summary["n_features"], 94)

    def test_03_rejects_candidate_and_archived_models_and_missing_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            art = root / "arts" / "temp.joblib"
            _save_dummy_ridge(art)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            rec_cand = ModelVersionRecord(
                model_name="temperature_2m__tree__hist_gbr_raw",
                version="1.0.0",
                target="temperature_2m",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(build_artifact_record(art, project_root=root),),
            )
            backend.register_version(rec_cand)
            resolver = RuntimeModelResolver(backend=backend)

            # Target with only a candidate model fails clearly and does NOT auto-promote
            with self.assertRaises(NoApprovedModelError) as ctx:
                resolver.resolve("temperature_2m")
            self.assertIn("candidate=1", str(ctx.exception))
            self.assertEqual(
                backend.get_version("temperature_2m__tree__hist_gbr_raw", "1.0.0").status,
                RegistryStatus.CANDIDATE,
            )

            # Target with zero models fails clearly
            with self.assertRaises(NoApprovedModelError):
                resolver.resolve("relative_humidity_2m")

            # Archived model is also rejected
            backend.promote_version("temperature_2m__tree__hist_gbr_raw", "1.0.0", reason="Temp")
            backend.archive_version("temperature_2m__tree__hist_gbr_raw", "1.0.0", reason="Retire")
            with self.assertRaises(NoApprovedModelError) as ctx_arch:
                resolver.resolve("temperature_2m")
            self.assertIn("archived=1", str(ctx_arch.exception))

            # Defense-in-depth: even if a broken backend returns a CANDIDATE in get_active_for_target, reject it
            faulty_resolver = RuntimeModelResolver(backend=_FaultyCandidateReturningBackend(rec_cand))
            with self.assertRaises(NoApprovedModelError):
                faulty_resolver.resolve_record("temperature_2m")

    def test_04_multiple_approved_models_and_precipitation_co_candidates_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            art_log = root / "arts" / "ridge_log1p.joblib"
            art_raw = root / "arts" / "ridge_raw.joblib"
            _save_dummy_ridge(art_log, slope=1.5)
            _save_dummy_ridge(art_raw, slope=2.5)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            for name, art_p, test_mae in (
                ("precipitation__linear__ridge_log1p", art_log, 0.2003),
                ("precipitation__linear__ridge_raw", art_raw, 0.2417),
            ):
                backend.register_version(
                    ModelVersionRecord(
                        model_name=name,
                        version="1.0.0",
                        target="precipitation",
                        model_family=ModelFamily.LINEAR,
                        estimator_type="Ridge",
                        artifacts=(build_artifact_record(art_p, project_root=root),),
                        feature_schema=_make_94_feature_schema(),
                        test_metrics=EvaluationMetricsRecord(split="test", metrics={"mae": test_mae}),
                        selection_role=SelectionRole.CO_CANDIDATE,
                    )
                )

            resolver = RuntimeModelResolver(backend=backend)

            # While both are CANDIDATE -> NoApprovedModelError noting co-candidates
            with self.assertRaises(NoApprovedModelError) as ctx_unapproved:
                resolver.resolve("precipitation")
            self.assertIn("Co-candidates", str(ctx_unapproved.exception))
            self.assertEqual(resolver.inspect_target_readiness("precipitation")["co_candidate_count"], 2)

            # Promote BOTH -> AmbiguousApprovedModelError rather than picking arbitrarily (even with test_metrics present)
            backend.promote_version("precipitation__linear__ridge_log1p", "1.0.0", reason="Co-candidate 1")
            backend.promote_version("precipitation__linear__ridge_raw", "1.0.0", reason="Co-candidate 2")
            self.assertEqual(
                resolver.inspect_target_readiness("precipitation")["readiness"],
                "ambiguous_multiple_approved",
            )
            with self.assertRaises(AmbiguousApprovedModelError) as ctx_amb:
                resolver.resolve("precipitation")
            self.assertIn("precipitation__linear__ridge_log1p", str(ctx_amb.exception))
            self.assertIn("precipitation__linear__ridge_raw", str(ctx_amb.exception))

    def test_05_composite_wind_direction_bundle_resolves_sin_and_cos(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sin_art = root / "arts" / "wind_sin.joblib"
            cos_art = root / "arts" / "wind_cos.joblib"
            sin_orig = _save_dummy_ridge(sin_art, slope=0.3)
            cos_orig = _save_dummy_ridge(cos_art, slope=-0.3)
            backend = LocalFilesystemRegistryBackend(registry_dir=root / "reg", project_root=root)

            rec = ModelVersionRecord(
                model_name="wind_direction_10m__tree__hist_gbr_sincos",
                version="1.0.0",
                target="wind_direction_10m",
                model_family=ModelFamily.TREE,
                estimator_type="2x HistGradientBoostingRegressor (sin, cos)",
                artifacts=(
                    build_artifact_record(sin_art, component="sin", project_root=root),
                    build_artifact_record(cos_art, component="cos", project_root=root),
                ),
                feature_schema=_make_94_feature_schema(),
                selection_role=SelectionRole.PRIMARY,
            )
            backend.register_version(rec)
            backend.promote_version("wind_direction_10m__tree__hist_gbr_sincos", "1.0.0", reason="Approve wind")

            resolver = RuntimeModelResolver(backend=backend)
            resolved = resolver.resolve("wind_direction_10m")
            self.assertTrue(resolved.is_composite_wind)
            self.assertFalse(resolved.is_algorithmic_baseline)
            self.assertEqual(set(resolved.estimators.keys()), {"sin", "cos"})
            np.testing.assert_allclose(
                resolved.get_estimator("sin").predict(np.array([[1.0]])),
                sin_orig.predict(np.array([[1.0]])),
            )
            np.testing.assert_allclose(
                resolved.get_estimator("cos").predict(np.array([[1.0]])),
                cos_orig.predict(np.array([[1.0]])),
            )
            with self.assertRaises(ModelNotFoundError):
                resolved.get_estimator("primary")

    def test_06_zero_artifact_algorithmic_baseline_and_abstract_backend_di(self) -> None:
        # Works with ANY ModelRegistryBackend implementation (using in-memory stub, not local FS)
        stub = _InMemoryRegistryStub()
        uv_rec = ModelVersionRecord(
            model_name="uv_index__baseline__seasonal_naive_24h",
            version="1.0.0",
            target="uv_index",
            model_family=ModelFamily.BASELINE,
            estimator_type="SeasonalNaive24h",
            artifacts=(),
            training_config={
                "implementation": "agentweather.models.baselines.predict_seasonal_naive",
                "uses_94_ml_feature_schema": False,
            },
            feature_schema=None,
            selection_role=SelectionRole.BENCHMARK_MAE_CONTENDER,
        )
        stub.register_version(uv_rec, estimators={})
        stub.promote_version("uv_index__baseline__seasonal_naive_24h", "1.0.0", reason="Test baseline")

        resolver = RuntimeModelResolver(backend=stub)
        resolved = resolver.resolve("uv_index")
        self.assertTrue(resolved.is_algorithmic_baseline)
        self.assertFalse(resolved.is_composite_wind)
        self.assertEqual(resolved.estimators, {})
        self.assertIsNone(resolved.feature_schema)
        self.assertEqual(
            resolved.training_config["implementation"],
            "agentweather.models.baselines.predict_seasonal_naive",
        )
        with self.assertRaises(ModelNotFoundError):
            resolved.get_estimator("primary")

        with self.assertRaises(RegistryValidationError):
            resolver.resolve("non_existent_target")

        # resolve_all_targets rejects partial readiness cleanly
        with self.assertRaises(NoApprovedModelError):
            resolver.resolve_all_targets(targets=("uv_index", "us_aqi"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
