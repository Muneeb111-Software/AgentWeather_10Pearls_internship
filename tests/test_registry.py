"""Synthetic unit tests for Phase 5 Step 1 Registry schema and backend interface."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import inspect
import sys
import unittest
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.registry import (  # noqa: E402
    ALLOWED_TARGETS,
    ArtifactIntegrityError,
    ArtifactRecord,
    DuplicateVersionError,
    EvaluationMetricsRecord,
    FeatureSchemaSpec,
    LineageRecord,
    LoadedModelBundle,
    ModelFamily,
    ModelNotFoundError,
    ModelRegistryBackend,
    ModelVersionRecord,
    RegistryStatus,
    RegistryValidationError,
    SelectionRole,
    TestMetricsImmutableError,
    assert_test_metrics_immutable,
)

SAMPLE_SHA_1 = "a" * 64
SAMPLE_SHA_2 = "b" * 64


def _make_schema(n: int = 4) -> FeatureSchemaSpec:
    return FeatureSchemaSpec(
        n_features=n,
        feature_columns=tuple(f"feat_{i}" for i in range(n)),
        origin_time_timezone="UTC",
        target_time_timezone="Asia/Karachi",
        horizon_min=1,
        horizon_max=24,
    )


def _make_artifact(component: str = "primary", sha: str = SAMPLE_SHA_1) -> ArtifactRecord:
    return ArtifactRecord(
        artifact_path=f"synthetic/models/{component}.joblib",
        component=component,
        sha256=sha,
        size_bytes=1024,
    )


class _InMemoryRegistryStub(ModelRegistryBackend):
    """Lightweight in-memory test double verifying ModelRegistryBackend contract."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], ModelVersionRecord] = {}
        self._estimators: dict[tuple[str, str], dict[str, Any]] = {}

    def register_version(
        self,
        record: ModelVersionRecord,
        *,
        estimators: dict[str, Any] | None = None,
    ) -> ModelVersionRecord:
        key = (record.model_name, record.version)
        if key in self._store:
            raise DuplicateVersionError(f"Duplicate: {key}")
        self._store[key] = record
        self._estimators[key] = dict(estimators or {})
        return record

    def get_version(self, model_name: str, version: str) -> ModelVersionRecord:
        key = (model_name, version)
        if key not in self._store:
            raise ModelNotFoundError(f"Missing: {key}")
        return self._store[key]

    def list_versions(
        self,
        target: str | None = None,
        model_name: str | None = None,
        model_family: ModelFamily | str | None = None,
        status: RegistryStatus | str | None = None,
        selection_role: SelectionRole | str | None = None,
    ) -> list[ModelVersionRecord]:
        if target is not None and target not in ALLOWED_TARGETS:
            raise RegistryValidationError(f"Unknown target '{target}'")
        results = list(self._store.values())
        if target is not None:
            results = [r for r in results if r.target == target]
        if model_name is not None:
            results = [r for r in results if r.model_name == model_name]
        if model_family is not None:
            fam = ModelFamily(model_family)
            results = [r for r in results if r.model_family == fam]
        if status is not None:
            st = RegistryStatus(status)
            results = [r for r in results if r.status == st]
        if selection_role is not None:
            sr = SelectionRole(selection_role)
            results = [r for r in results if r.selection_role == sr]
        return sorted(results, key=lambda r: (r.target, r.model_name, r.version))

    def get_active_for_target(
        self,
        target: str,
        *,
        include_co_candidates: bool = True,
    ) -> list[ModelVersionRecord]:
        if target not in ALLOWED_TARGETS:
            raise RegistryValidationError(f"Unknown target '{target}'")
        approved = self.list_versions(target=target, status=RegistryStatus.APPROVED)
        if not include_co_candidates:
            approved = [r for r in approved if r.selection_role != SelectionRole.CO_CANDIDATE]
        return approved

    def promote_version(
        self,
        model_name: str,
        version: str,
        *,
        reason: str | None = None,
    ) -> ModelVersionRecord:
        existing = self.get_version(model_name, version)
        updated = existing.with_status(RegistryStatus.APPROVED, reason=reason)
        assert_test_metrics_immutable(existing, updated)
        self._store[(model_name, version)] = updated
        return updated

    def archive_version(
        self,
        model_name: str,
        version: str,
        *,
        reason: str | None = None,
    ) -> ModelVersionRecord:
        existing = self.get_version(model_name, version)
        updated = existing.with_status(RegistryStatus.ARCHIVED, reason=reason)
        assert_test_metrics_immutable(existing, updated)
        self._store[(model_name, version)] = updated
        return updated

    def verify_artifacts(self, model_name: str, version: str) -> bool:
        _ = self.get_version(model_name, version)
        return True

    def load_model_bundle(
        self,
        model_name: str,
        version: str,
        *,
        verify_checksums: bool = True,
    ) -> LoadedModelBundle:
        if verify_checksums:
            self.verify_artifacts(model_name, version)
        rec = self.get_version(model_name, version)
        return LoadedModelBundle(record=rec, estimators=self._estimators[(model_name, version)])


class TestRegistrySchemaAndInterface(unittest.TestCase):
    """Verify Phase 5 Step 1 registry schema invariants and abstract contract."""

    def test_01_valid_and_invalid_registry_statuses(self) -> None:
        self.assertEqual(
            {s.value for s in RegistryStatus},
            {"candidate", "approved", "archived"},
        )
        for status in ("candidate", "approved", "archived", RegistryStatus.CANDIDATE):
            rec = ModelVersionRecord(
                model_name="synthetic_aqi",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(_make_artifact(),),
                status=status,
            )
            self.assertIsInstance(rec.status, RegistryStatus)

        for bad_status in ("production", "staging", "", 123):
            with self.assertRaises(RegistryValidationError):
                ModelVersionRecord(
                    model_name="synthetic_aqi",
                    version="1.0.0",
                    target="us_aqi",
                    model_family=ModelFamily.TREE,
                    estimator_type="HistGradientBoostingRegressor",
                    artifacts=(_make_artifact(),),
                    status=bad_status,  # type: ignore[arg-type]
                )

    def test_02_required_identity_target_and_utc_timestamp_validation(self) -> None:
        self.assertEqual(len(ALLOWED_TARGETS), 8)
        for t in ALLOWED_TARGETS:
            rec = ModelVersionRecord(
                model_name=f"model_{t}",
                version="1.0.0",
                target=t,
                model_family=ModelFamily.LINEAR,
                estimator_type="Ridge",
                artifacts=(_make_artifact(),),
            )
            self.assertEqual(rec.target, t)
            self.assertEqual(rec.created_at_utc.utcoffset(), timedelta(0))

        # Blank name, invalid semver, unsupported target
        with self.assertRaises(RegistryValidationError):
            ModelVersionRecord(
                model_name="   ",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.LINEAR,
                estimator_type="Ridge",
                artifacts=(_make_artifact(),),
            )
        with self.assertRaises(RegistryValidationError):
            ModelVersionRecord(
                model_name="bad_ver",
                version="v1.0",
                target="us_aqi",
                model_family=ModelFamily.LINEAR,
                estimator_type="Ridge",
                artifacts=(_make_artifact(),),
            )
        with self.assertRaises(RegistryValidationError):
            ModelVersionRecord(
                model_name="bad_target",
                version="1.0.0",
                target="dew_point_2m",
                model_family=ModelFamily.LINEAR,
                estimator_type="Ridge",
                artifacts=(_make_artifact(),),
            )

        # Reject naive datetime and non-UTC timezone (+05:00 Asia/Karachi)
        with self.assertRaises(RegistryValidationError):
            ModelVersionRecord(
                model_name="naive_ts",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(_make_artifact(),),
                created_at_utc=datetime(2026, 1, 1, 0, 0, 0),
            )
        with self.assertRaises(RegistryValidationError):
            ModelVersionRecord(
                model_name="pkt_ts",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(_make_artifact(),),
                created_at_utc=datetime(2026, 1, 1, 5, 0, 0, tzinfo=ZoneInfo("Asia/Karachi")),
            )

    def test_03_artifact_validation_and_duplicate_components(self) -> None:
        with self.assertRaises(RegistryValidationError):
            ArtifactRecord(artifact_path="", component="primary", sha256=SAMPLE_SHA_1, size_bytes=10)
        with self.assertRaises(RegistryValidationError):
            ArtifactRecord(artifact_path="a.joblib", component="primary", sha256="not_hex", size_bytes=10)
        with self.assertRaises(RegistryValidationError):
            ArtifactRecord(artifact_path="a.joblib", component="primary", sha256=SAMPLE_SHA_1, size_bytes=-1)
        with self.assertRaises(RegistryValidationError):
            ArtifactRecord(
                artifact_path="a.joblib",
                component="primary",
                sha256=SAMPLE_SHA_1,
                size_bytes=True,  # type: ignore[arg-type]
            )

        # Duplicate component names inside one record must fail
        with self.assertRaises(RegistryValidationError):
            ModelVersionRecord(
                model_name="dup_comp",
                version="1.0.0",
                target="wind_direction_10m",
                model_family=ModelFamily.TREE,
                estimator_type="2x HistGradientBoostingRegressor",
                artifacts=(_make_artifact("sin", SAMPLE_SHA_1), _make_artifact("sin", SAMPLE_SHA_2)),
            )

        # Serialized ML models cannot have empty artifacts
        with self.assertRaises(RegistryValidationError):
            ModelVersionRecord(
                model_name="no_art_tree",
                version="1.0.0",
                target="us_aqi",
                model_family=ModelFamily.TREE,
                estimator_type="HistGradientBoostingRegressor",
                artifacts=(),
            )

    def test_04_composite_wind_model_and_empty_baseline_with_optional_schema(self) -> None:
        # Composite wind direction model with separate sin & cos artifacts + reduced custom schema
        wind_rec = ModelVersionRecord(
            model_name="wind_direction_10m__tree__hist_gbr_sincos",
            version="1.0.0",
            target="wind_direction_10m",
            model_family=ModelFamily.TREE,
            estimator_type="2x HistGradientBoostingRegressor (sin, cos)",
            artifacts=(
                ArtifactRecord(
                    artifact_path="models/phase4/tree/wind_direction_10m/hist_gbr_sin.joblib",
                    component="sin",
                    sha256=SAMPLE_SHA_1,
                    size_bytes=683206,
                ),
                ArtifactRecord(
                    artifact_path="models/phase4/tree/wind_direction_10m/hist_gbr_cos.joblib",
                    component="cos",
                    sha256=SAMPLE_SHA_2,
                    size_bytes=683206,
                ),
            ),
            metadata_paths=(
                "models/phase4/tree/wind_direction_10m/hist_gbr_sin_metadata.json",
                "models/phase4/tree/wind_direction_10m/hist_gbr_cos_metadata.json",
            ),
            feature_schema=_make_schema(n=12),
            selection_role=SelectionRole.PRIMARY,
        )
        self.assertEqual(len(wind_rec.artifacts), 2)
        self.assertEqual(wind_rec.artifact_checksums, {"sin": SAMPLE_SHA_1, "cos": SAMPLE_SHA_2})
        self.assertFalse(wind_rec.is_algorithmic_baseline)

        bundle = LoadedModelBundle(record=wind_rec, estimators={"sin": object(), "cos": object()})
        self.assertEqual(set(bundle.estimators.keys()), {"sin", "cos"})
        with self.assertRaises(ArtifactIntegrityError):
            LoadedModelBundle(record=wind_rec, estimators={"sin": object()})

        # Algorithmic baseline with zero serialized artifacts and absent feature_schema
        uv_naive = ModelVersionRecord(
            model_name="uv_index__baseline__seasonal_naive_24h",
            version="1.0.0",
            target="uv_index",
            model_family=ModelFamily.BASELINE,
            estimator_type="SeasonalNaive24h",
            artifacts=(),
            metadata_paths=(),
            training_config={"lookback_hours": 24, "rule": "y(t0 + h) = y(t0 + h - 24h)"},
            feature_schema=None,
            selection_role=SelectionRole.BENCHMARK_MAE_CONTENDER,
        )
        self.assertTrue(uv_naive.is_algorithmic_baseline)
        self.assertIsNone(uv_naive.feature_schema)
        rt = ModelVersionRecord.from_dict(uv_naive.to_dict())
        self.assertEqual(rt.artifacts, ())
        self.assertIsNone(rt.feature_schema)

    def test_05_feature_schema_validation(self) -> None:
        custom = _make_schema(n=6)
        self.assertEqual(custom.n_features, 6)
        self.assertEqual(FeatureSchemaSpec.from_dict(custom.to_dict()), custom)

        # Length mismatch
        with self.assertRaises(RegistryValidationError):
            FeatureSchemaSpec(n_features=5, feature_columns=("a", "b", "c"))
        # Duplicate names
        with self.assertRaises(RegistryValidationError):
            FeatureSchemaSpec(n_features=3, feature_columns=("a", "b", "a"))
        # Bad horizon range
        with self.assertRaises(RegistryValidationError):
            FeatureSchemaSpec(n_features=2, feature_columns=("a", "b"), horizon_min=10, horizon_max=5)

    def test_06_validation_and_immutable_test_metrics(self) -> None:
        val_rec = EvaluationMetricsRecord(
            split="validation",
            metrics={"mae": 8.38, "rmse": 12.58, "r2": 0.83},
            n_origins=5088,
            n_horizons=24,
        )
        test_rec_1 = EvaluationMetricsRecord(
            split="test",
            metrics={"mae": 9.55, "rmse": 14.50, "r2": 0.75},
            n_origins=8736,
            n_horizons=24,
            origin_range_utc=(
                datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
                datetime(2025, 12, 30, 23, 0, tzinfo=timezone.utc),
            ),
        )
        self.assertTrue(test_rec_1.read_only)

        # Non-finite metric rejected
        with self.assertRaises(RegistryValidationError):
            EvaluationMetricsRecord(split="validation", metrics={"mae": float("nan")})

        rec = ModelVersionRecord(
            model_name="us_aqi__tree__hist_gbr_raw",
            version="1.0.0",
            target="us_aqi",
            model_family=ModelFamily.TREE,
            estimator_type="HistGradientBoostingRegressor",
            artifacts=(_make_artifact(),),
            validation_metrics=val_rec,
        )
        rec_with_test = rec.with_test_metrics(test_rec_1)
        self.assertIsNotNone(rec_with_test.test_metrics)
        self.assertEqual(rec_with_test.validation_metrics, val_rec)

        # Direct attribute assignment is blocked
        with self.assertRaises(FrozenInstanceError):
            rec_with_test.test_metrics = None  # type: ignore[misc]

        # Replacing already-recorded test_metrics via with_test_metrics must raise
        test_rec_2 = EvaluationMetricsRecord(split="test", metrics={"mae": 1.0, "rmse": 2.0, "r2": 0.99})
        with self.assertRaises(TestMetricsImmutableError):
            rec_with_test.with_test_metrics(test_rec_2)

        # Backend update guard rejects replacing or clearing test_metrics
        with self.assertRaises(TestMetricsImmutableError):
            assert_test_metrics_immutable(rec_with_test, rec)

        # Validation status promotion preserves test_metrics and logs lineage
        promoted = rec_with_test.with_status(RegistryStatus.APPROVED, reason="Step 4/5 verified")
        self.assertEqual(promoted.test_metrics, rec_with_test.test_metrics)
        self.assertEqual(len(promoted.lineage.status_history), 1)
        self.assertEqual(promoted.lineage.status_history[0].to_status, RegistryStatus.APPROVED)

    def test_07_multiple_precipitation_candidates_and_no_auto_archive(self) -> None:
        stub = _InMemoryRegistryStub()
        r_log = ModelVersionRecord(
            model_name="precipitation__linear__ridge_log1p",
            version="1.0.0",
            target="precipitation",
            model_family=ModelFamily.LINEAR,
            estimator_type="TransformedTargetRegressor(Ridge)",
            artifacts=(_make_artifact("primary", SAMPLE_SHA_1),),
            selection_role=SelectionRole.CO_CANDIDATE,
            lineage=LineageRecord(source_commit="31f80563ccd9540448d647571bedbdf7c96df19b"),
        )
        r_raw = ModelVersionRecord(
            model_name="precipitation__linear__ridge_raw",
            version="1.0.0",
            target="precipitation",
            model_family=ModelFamily.LINEAR,
            estimator_type="Ridge",
            artifacts=(_make_artifact("primary", SAMPLE_SHA_2),),
            selection_role=SelectionRole.CO_CANDIDATE,
        )
        stub.register_version(r_log, estimators={"primary": object()})
        stub.register_version(r_raw, estimators={"primary": object()})

        # Initially both are candidates; neither is auto-promoted
        self.assertEqual(stub.get_active_for_target("precipitation"), [])
        self.assertEqual(len(stub.list_versions(target="precipitation", status=RegistryStatus.CANDIDATE)), 2)

        # Promoting ridge_log1p must NOT auto-archive ridge_raw
        stub.promote_version("precipitation__linear__ridge_log1p", "1.0.0", reason="MAE/DryMAE co-candidate")
        raw_after = stub.get_version("precipitation__linear__ridge_raw", "1.0.0")
        self.assertEqual(raw_after.status, RegistryStatus.CANDIDATE)

        # Both co-candidates can also be explicitly promoted simultaneously
        stub.promote_version("precipitation__linear__ridge_raw", "1.0.0", reason="RMSE/WetMAE co-candidate")
        active_precip = stub.get_active_for_target("precipitation")
        self.assertEqual(len(active_precip), 2)

        # Archiving requires explicit call
        stub.archive_version("precipitation__linear__ridge_raw", "1.0.0", reason="Explicit archive test")
        self.assertEqual(stub.get_version("precipitation__linear__ridge_raw", "1.0.0").status, RegistryStatus.ARCHIVED)

    def test_08_interface_contract_and_signatures(self) -> None:
        # Abstract base class cannot be instantiated directly
        with self.assertRaises(TypeError):
            ModelRegistryBackend()  # type: ignore[abstract]

        expected_methods = {
            "register_version": ["self", "record"],
            "get_version": ["self", "model_name", "version"],
            "list_versions": ["self", "target", "model_name", "model_family", "status", "selection_role"],
            "get_active_for_target": ["self", "target", "include_co_candidates"],
            "promote_version": ["self", "model_name", "version", "reason"],
            "archive_version": ["self", "model_name", "version", "reason"],
            "verify_artifacts": ["self", "model_name", "version"],
            "load_model_bundle": ["self", "model_name", "version", "verify_checksums"],
        }
        for method_name, expected_params in expected_methods.items():
            method = getattr(ModelRegistryBackend, method_name)
            params = list(inspect.signature(method).parameters.keys())
            self.assertEqual(params, expected_params)


if __name__ == "__main__":
    unittest.main(verbosity=2)
