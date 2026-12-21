"""Deterministic importer for registering Phase 4 models, metadata, and metrics."""

import json
import math
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from agentweather.models.config import (
    PROJECT_ROOT,
    TEST_END_UTC,
    TEST_ROWS,
    TEST_START_UTC,
    TRAIN_END_UTC,
    TRAIN_USABLE_ROWS,
    TRAIN_USABLE_START_UTC,
    VALIDATION_END_UTC,
    VALIDATION_ROWS,
    VALIDATION_START_UTC,
)
from agentweather.registry.base import ModelRegistryBackend
from agentweather.registry.local_backend import (
    LocalFilesystemRegistryBackend,
    build_artifact_record,
)
from agentweather.registry.schema import (
    ArtifactIntegrityError,
    ArtifactRecord,
    DuplicateVersionError,
    EvaluationMetricsRecord,
    FeatureSchemaSpec,
    LineageRecord,
    ModelFamily,
    ModelVersionRecord,
    RegistryStatus,
    RegistryValidationError,
    SelectionRole,
    assert_test_metrics_immutable,
)

PHASE4_SOURCE_COMMIT = "31f80563ccd9540448d647571bedbdf7c96df19b"
INITIAL_VERSION = "1.0.0"

EXPECTED_LINEAR_COUNT = 12
EXPECTED_TREE_COUNT = 9
EXPECTED_BASELINE_COUNT = 1
EXPECTED_LOGICAL_MODEL_COUNT = 22
EXPECTED_ARTIFACT_COUNT = 22

_VALIDATION_METRIC_KEYS = (
    "mae",
    "rmse",
    "r2",
    "wet_mae",
    "dry_mae",
    "wet_count",
    "dry_count",
    "brier_score",
    "log_loss",
    "roc_auc",
    "pr_auc",
    "circular_mae_deg",
    "circular_rmse_deg",
    "non_calm_circular_mae_deg",
    "calm_circular_mae_deg",
    "calm_count",
    "non_calm_count",
)

_TEST_METRIC_KEYS = _VALIDATION_METRIC_KEYS

_SELECTION_ROLE_MAP: dict[str, SelectionRole] = {
    "selected_primary": SelectionRole.PRIMARY,
    "selected_co_candidate": SelectionRole.CO_CANDIDATE,
    "benchmark_mae_contender": SelectionRole.BENCHMARK_MAE_CONTENDER,
    "not_selected": SelectionRole.REFERENCE,
}


@dataclass(frozen=True)
class ImportSummary:
    """Structured report returned by ``import_phase4_models``."""

    discovered_linear_count: int
    discovered_tree_count: int
    discovered_baseline_count: int
    discovered_logical_count: int
    discovered_artifact_count: int
    registered_count: int
    skipped_existing_count: int
    dry_run: bool
    registered_models: tuple[str, ...]
    skipped_models: tuple[str, ...]


def make_canonical_model_name(
    target: str,
    model_family: ModelFamily | str,
    source_model_name: str,
) -> str:
    """Build collision-free registry identifier ``<target>__<family>__<source_model_name>``."""
    fam = ModelFamily(model_family).value
    return f"{target}__{fam}__{source_model_name}"


def _runtime_package_versions() -> dict[str, str]:
    """Return active verified runtime versions used during Phase 4 execution."""
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def _extract_finite_metrics(row: pd.Series, candidate_keys: tuple[str, ...]) -> dict[str, float]:
    """Extract only finite numeric metric columns from a report CSV row."""
    extracted: dict[str, float] = {}
    for key in candidate_keys:
        if key not in row.index:
            continue
        val = row[key]
        if pd.isna(val):
            continue
        num = float(val)
        if not math.isfinite(num):
            raise RegistryValidationError(f"Non-finite metric value in report column '{key}': {val}")
        extracted[key] = num
    if not extracted:
        raise RegistryValidationError("Report row yielded zero valid metrics.")
    return extracted


def _load_required_reports(reports_dir: Path) -> dict[str, Any]:
    """Validate existence and load required Phase 4 validation and test report files."""
    required_files = {
        "validation_baseline_overall": reports_dir / "validation_baseline_overall.csv",
        "linear_validation_overall": reports_dir / "linear_validation_overall.csv",
        "tree_validation_overall": reports_dir / "tree_validation_overall.csv",
        "model_family_comparison": reports_dir / "model_family_comparison.csv",
        "candidate_selection_md": reports_dir / "candidate_selection_report.md",
        "test_evaluation_overall": reports_dir / "test_evaluation_overall.csv",
        "test_evaluation_by_horizon": reports_dir / "test_evaluation_by_horizon.csv",
        "final_test_evaluation_md": reports_dir / "final_test_evaluation_report.md",
    }
    missing = [str(path) for path in required_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Phase 4 report file(s): {', '.join(missing)}"
        )

    return {
        "validation_baseline_overall": pd.read_csv(required_files["validation_baseline_overall"]),
        "linear_validation_overall": pd.read_csv(required_files["linear_validation_overall"]),
        "tree_validation_overall": pd.read_csv(required_files["tree_validation_overall"]),
        "model_family_comparison": pd.read_csv(required_files["model_family_comparison"]),
        "test_evaluation_overall": pd.read_csv(required_files["test_evaluation_overall"]),
        "test_evaluation_by_horizon": pd.read_csv(required_files["test_evaluation_by_horizon"]),
        "paths": required_files,
    }


def _read_metadata_json(meta_path: Path) -> dict[str, Any]:
    """Load and parse one Phase 4 metadata JSON file cleanly."""
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryValidationError(f"Failed to read metadata JSON {meta_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RegistryValidationError(f"Expected JSON object in {meta_path}.")
    return payload


def _build_feature_schema_from_meta(meta: dict[str, Any], meta_path: Path) -> FeatureSchemaSpec:
    """Construct validated ``FeatureSchemaSpec`` from a linear or tree metadata dict."""
    cols = meta.get("feature_columns")
    n_features = meta.get("n_features")
    if not isinstance(cols, list) or not isinstance(n_features, int):
        raise RegistryValidationError(f"Missing 'feature_columns'/'n_features' in {meta_path}.")

    horizon_desc = (
        meta.get("horizon_conditioned_architecture")
        or meta.get("horizon_feature")
        or "horizon_conditioned_long_format"
    )
    return FeatureSchemaSpec(
        n_features=n_features,
        feature_columns=tuple(cols),
        origin_time_timezone="UTC",
        target_time_timezone="Asia/Karachi",
        horizon_min=1,
        horizon_max=24,
        architecture=str(horizon_desc),
    )


def _lookup_unique_report_row(
    df: pd.DataFrame,
    *,
    target: str,
    family: str,
    model: str,
    report_name: str,
) -> pd.Series | None:
    """Find at most one matching row for ``(target, family, model)``; fail if ambiguous."""
    mask = (df["target"] == target) & (df["family"] == family) & (df["model"] == model)
    matches = df.loc[mask]
    if len(matches) > 1:
        raise RegistryValidationError(
            f"Ambiguous multiple rows in {report_name} for ({target}, {family}, {model})."
        )
    if matches.empty:
        return None
    return matches.iloc[0]


def _build_validation_metrics_record(
    *,
    row: pd.Series,
    val_range_utc: tuple[datetime, datetime] | None,
    report_rel_path: str,
) -> EvaluationMetricsRecord:
    """Create ``EvaluationMetricsRecord`` strictly for the validation split."""
    return EvaluationMetricsRecord(
        split="validation",
        metrics=_extract_finite_metrics(row, _VALIDATION_METRIC_KEYS),
        n_origins=int(row["n_origins"]) if "n_origins" in row and pd.notna(row["n_origins"]) else None,
        n_horizons=int(row["n_horizons"]) if "n_horizons" in row and pd.notna(row["n_horizons"]) else None,
        origin_range_utc=val_range_utc,
        read_only=False,
        report_path=report_rel_path,
    )


def _build_test_metrics_record(
    *,
    row: pd.Series,
    test_horizon_df: pd.DataFrame,
    target: str,
    family: str,
    model: str,
    report_rel_path: str,
) -> EvaluationMetricsRecord:
    """Create immutable read-only ``EvaluationMetricsRecord`` strictly from frozen test reports."""
    h_sub = test_horizon_df[
        (test_horizon_df["target"] == target)
        & (test_horizon_df["family"] == family)
        & (test_horizon_df["model"] == model)
    ]
    if sorted(h_sub["horizon"].astype(int).tolist()) != list(range(1, 25)):
        raise RegistryValidationError(
            f"test_evaluation_by_horizon.csv missing h01..h24 coverage for ({target}, {family}, {model})."
        )

    n_origins = int(row["n_origins"])
    n_horizons = int(row["n_horizons"])
    test_range_utc: tuple[datetime, datetime] | None = None
    if n_origins == TEST_ROWS:
        test_range_utc = (TEST_START_UTC.to_pydatetime(), TEST_END_UTC.to_pydatetime())

    return EvaluationMetricsRecord(
        split="test",
        metrics=_extract_finite_metrics(row, _TEST_METRIC_KEYS),
        n_origins=n_origins,
        n_horizons=n_horizons,
        origin_range_utc=test_range_utc,
        read_only=True,
        report_path=report_rel_path,
    )


def _resolve_date_ranges_from_meta(meta: dict[str, Any]) -> tuple[dict[str, str] | None, tuple[datetime, datetime] | None]:
    """Extract or derive UTC train/validation date ranges consistent with Phase 4 metadata."""
    train_range = meta.get("train_origin_range_utc")
    val_range_raw = meta.get("validation_origin_range_utc")

    if train_range is None and meta.get("n_train_origins") == TRAIN_USABLE_ROWS:
        train_range = {
            "start": TRAIN_USABLE_START_UTC.to_pydatetime().isoformat(),
            "end": TRAIN_END_UTC.to_pydatetime().isoformat(),
        }

    val_range_tuple: tuple[datetime, datetime] | None = None
    if isinstance(val_range_raw, dict) and "start" in val_range_raw and "end" in val_range_raw:
        val_range_tuple = (
            datetime.fromisoformat(val_range_raw["start"]),
            datetime.fromisoformat(val_range_raw["end"]),
        )
    elif meta.get("n_val_origins") == VALIDATION_ROWS:
        val_range_tuple = (
            VALIDATION_START_UTC.to_pydatetime(),
            VALIDATION_END_UTC.to_pydatetime(),
        )

    return train_range, val_range_tuple


def _normalize_linear_entry(
    *,
    meta_path: Path,
    project_root: Path,
    family_comp_df: pd.DataFrame,
    linear_overall_df: pd.DataFrame,
    test_overall_df: pd.DataFrame,
    test_horizon_df: pd.DataFrame,
    runtime_pkgs: dict[str, str],
) -> ModelVersionRecord:
    """Build a normalized ``ModelVersionRecord`` from one Phase 4 linear metadata JSON."""
    meta = _read_metadata_json(meta_path)
    target = meta["target"]
    source_name = meta["model_name"]
    estimator_type = meta["model_type"]

    art_path = meta_path.parent / meta["artifact_file"]
    artifact_rec = build_artifact_record(art_path, component="primary", project_root=project_root)

    comp_row = _lookup_unique_report_row(
        family_comp_df,
        target=target,
        family="linear",
        model=source_name,
        report_name="model_family_comparison.csv",
    )
    if comp_row is None:
        raise RegistryValidationError(
            f"Missing validation comparison row for linear model ({target}, {source_name})."
        )

    # Confirm consistency with linear_validation_overall.csv
    lin_check = linear_overall_df[
        (linear_overall_df["target"] == target) & (linear_overall_df["model"] == source_name)
    ]
    if len(lin_check) != 1:
        raise RegistryValidationError(
            f"Expected 1 row in linear_validation_overall.csv for ({target}, {source_name}), got {len(lin_check)}."
        )

    train_range, val_range_utc = _resolve_date_ranges_from_meta(meta)
    if target == "wind_direction_10m":
        target_component = "deg_to_sin_cos"
    elif target == "rain_flag":
        target_component = "binary_rain_flag"
    elif meta.get("target_transform") == "log1p":
        target_component = "log1p(y)"
    else:
        target_component = "raw"

    training_config = {
        "hyperparameters": dict(meta.get("hyperparameters", {})),
        "target_component": target_component,
        "target_transform": meta.get("target_transform", "none"),
        "inverse_transform": meta.get("inverse_transform", "none"),
        "post_processing": meta.get("post_processing", "none"),
        "clip_min": meta.get("clip_min"),
        "clip_max": meta.get("clip_max"),
        "random_state": meta.get("random_state"),
        "n_train_origins": meta.get("n_train_origins"),
        "n_train_long_rows": meta.get("n_train_long_rows"),
        "train_origin_range_utc": train_range,
    }

    val_metrics = _build_validation_metrics_record(
        row=comp_row,
        val_range_utc=val_range_utc,
        report_rel_path="reports/phase4/model_family_comparison.csv",
    )

    test_row = _lookup_unique_report_row(
        test_overall_df,
        target=target,
        family="linear",
        model=source_name,
        report_name="test_evaluation_overall.csv",
    )
    test_metrics = (
        _build_test_metrics_record(
            row=test_row,
            test_horizon_df=test_horizon_df,
            target=target,
            family="linear",
            model=source_name,
            report_rel_path="reports/phase4/test_evaluation_overall.csv",
        )
        if test_row is not None
        else None
    )

    raw_sel = str(comp_row["selection_status"])
    if raw_sel not in _SELECTION_ROLE_MAP:
        raise RegistryValidationError(f"Unknown selection_status '{raw_sel}' for ({target}, {source_name}).")

    rel_meta = meta_path.resolve().relative_to(project_root.resolve()).as_posix()
    lineage = LineageRecord(
        source_commit=PHASE4_SOURCE_COMMIT,
        source_phase="phase4_step2_linear",
        selection_report_path="reports/phase4/candidate_selection_report.md",
        test_report_path="reports/phase4/final_test_evaluation_report.md" if test_metrics else None,
        notes="Imported from Phase 4 linear artifacts; package versions and date ranges filled from active runtime/config.",
    )

    return ModelVersionRecord(
        model_name=make_canonical_model_name(target, ModelFamily.LINEAR, source_name),
        version=INITIAL_VERSION,
        target=target,
        model_family=ModelFamily.LINEAR,
        estimator_type=estimator_type,
        artifacts=(artifact_rec,),
        metadata_paths=(rel_meta,),
        training_config=training_config,
        feature_schema=_build_feature_schema_from_meta(meta, meta_path),
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        package_versions=dict(meta.get("package_versions") or runtime_pkgs),
        lineage=lineage,
        status=RegistryStatus.CANDIDATE,
        selection_role=_SELECTION_ROLE_MAP[raw_sel],
        source_model_name=source_name,
        description=f"Phase 4 Step 2 linear model ({source_name}) for {target}.",
    )


def _normalize_tree_entries(
    *,
    tree_meta_paths: list[Path],
    project_root: Path,
    family_comp_df: pd.DataFrame,
    tree_overall_df: pd.DataFrame,
    test_overall_df: pd.DataFrame,
    test_horizon_df: pd.DataFrame,
) -> list[ModelVersionRecord]:
    """Normalize Phase 4 tree metadata JSONs, grouping paired wind sin/cos into one logical entry."""
    records: list[ModelVersionRecord] = []
    consumed_paths: set[Path] = set()
    resolved_root = project_root.resolve()

    for meta_path in tree_meta_paths:
        if meta_path in consumed_paths:
            continue
        meta = _read_metadata_json(meta_path)
        target = meta["target"]

        if meta.get("paired_component_artifact"):
            sin_meta_path = meta_path.parent / "hist_gbr_sin_metadata.json"
            cos_meta_path = meta_path.parent / "hist_gbr_cos_metadata.json"
            if not sin_meta_path.is_file() or not cos_meta_path.is_file():
                raise ArtifactIntegrityError(
                    f"Composite wind_direction_10m entry missing paired metadata in {meta_path.parent}."
                )
            consumed_paths.update({sin_meta_path, cos_meta_path})

            sin_meta = _read_metadata_json(sin_meta_path)
            cos_meta = _read_metadata_json(cos_meta_path)
            sin_art = build_artifact_record(
                sin_meta_path.parent / sin_meta["artifact_file"],
                component="sin",
                project_root=project_root,
            )
            cos_art = build_artifact_record(
                cos_meta_path.parent / cos_meta["artifact_file"],
                component="cos",
                project_root=project_root,
            )
            source_name = "hist_gbr_sincos"
            estimator_type = "2x HistGradientBoostingRegressor (sin, cos)"
            artifacts = (sin_art, cos_art)
            meta_paths_tuple = (
                sin_meta_path.resolve().relative_to(resolved_root).as_posix(),
                cos_meta_path.resolve().relative_to(resolved_root).as_posix(),
            )
            base_meta = sin_meta
        else:
            consumed_paths.add(meta_path)
            source_name = meta["model_name"]
            estimator_type = meta["model_class"]
            art_rec = build_artifact_record(
                meta_path.parent / meta["artifact_file"],
                component="primary",
                project_root=project_root,
            )
            artifacts = (art_rec,)
            meta_paths_tuple = (meta_path.resolve().relative_to(resolved_root).as_posix(),)
            base_meta = meta

        comp_row = _lookup_unique_report_row(
            family_comp_df,
            target=target,
            family="tree",
            model=source_name,
            report_name="model_family_comparison.csv",
        )
        if comp_row is None:
            raise RegistryValidationError(
                f"Missing validation comparison row for tree model ({target}, {source_name})."
            )

        tree_check = tree_overall_df[
            (tree_overall_df["target"] == target) & (tree_overall_df["model"] == source_name)
        ]
        if len(tree_check) != 1:
            raise RegistryValidationError(
                f"Expected 1 row in tree_validation_overall.csv for ({target}, {source_name}), got {len(tree_check)}."
            )

        train_range, val_range_utc = _resolve_date_ranges_from_meta(base_meta)
        constraints = base_meta.get("output_constraints") or {}
        training_config = {
            "hyperparameters": dict(base_meta.get("model_parameters", {})),
            "target_component": base_meta.get("target_component"),
            "target_transform": base_meta.get("target_transform", "none"),
            "inverse_transform": base_meta.get("inverse_transform", "none"),
            "post_processing": base_meta.get("post_processing", "none"),
            "clip_min": constraints.get("clip_min"),
            "clip_max": constraints.get("clip_max"),
            "random_state": base_meta.get("random_state"),
            "n_train_origins": base_meta.get("n_train_origins"),
            "n_train_long_rows": base_meta.get("n_train_long_rows"),
            "train_origin_range_utc": train_range,
        }

        val_metrics = _build_validation_metrics_record(
            row=comp_row,
            val_range_utc=val_range_utc,
            report_rel_path="reports/phase4/model_family_comparison.csv",
        )

        test_row = _lookup_unique_report_row(
            test_overall_df,
            target=target,
            family="tree",
            model=source_name,
            report_name="test_evaluation_overall.csv",
        )
        test_metrics = (
            _build_test_metrics_record(
                row=test_row,
                test_horizon_df=test_horizon_df,
                target=target,
                family="tree",
                model=source_name,
                report_rel_path="reports/phase4/test_evaluation_overall.csv",
            )
            if test_row is not None
            else None
        )

        raw_sel = str(comp_row["selection_status"])
        if raw_sel not in _SELECTION_ROLE_MAP:
            raise RegistryValidationError(
                f"Unknown selection_status '{raw_sel}' for ({target}, {source_name})."
            )

        lineage = LineageRecord(
            source_commit=PHASE4_SOURCE_COMMIT,
            source_phase="phase4_step3_tree",
            selection_report_path="reports/phase4/candidate_selection_report.md",
            test_report_path="reports/phase4/final_test_evaluation_report.md" if test_metrics else None,
            notes="Imported from Phase 4 tree artifacts.",
        )

        records.append(
            ModelVersionRecord(
                model_name=make_canonical_model_name(target, ModelFamily.TREE, source_name),
                version=INITIAL_VERSION,
                target=target,
                model_family=ModelFamily.TREE,
                estimator_type=estimator_type,
                artifacts=artifacts,
                metadata_paths=meta_paths_tuple,
                training_config=training_config,
                feature_schema=_build_feature_schema_from_meta(base_meta, meta_path),
                validation_metrics=val_metrics,
                test_metrics=test_metrics,
                package_versions=dict(base_meta.get("package_versions", {})),
                lineage=lineage,
                status=RegistryStatus.CANDIDATE,
                selection_role=_SELECTION_ROLE_MAP[raw_sel],
                source_model_name=source_name,
                description=f"Phase 4 Step 3 tree model ({source_name}) for {target}.",
            )
        )

    return records


def _build_uv_seasonal_naive_benchmark_entry(
    *,
    family_comp_df: pd.DataFrame,
    baseline_overall_df: pd.DataFrame,
    test_overall_df: pd.DataFrame,
    test_horizon_df: pd.DataFrame,
    runtime_pkgs: dict[str, str],
) -> ModelVersionRecord:
    """Create registry record for the zero-artifact UV seasonal_naive_24h benchmark."""
    comp_row = _lookup_unique_report_row(
        family_comp_df,
        target="uv_index",
        family="baseline",
        model="seasonal_naive_24h",
        report_name="model_family_comparison.csv",
    )
    if comp_row is None:
        raise RegistryValidationError(
            "Missing validation comparison row for (uv_index, baseline, seasonal_naive_24h)."
        )

    base_check = baseline_overall_df[
        (baseline_overall_df["target"] == "uv_index")
        & (baseline_overall_df["model"] == "seasonal_naive_24h")
    ]
    if len(base_check) != 1:
        raise RegistryValidationError(
            "Expected 1 row in validation_baseline_overall.csv for (uv_index, seasonal_naive_24h)."
        )

    val_range_utc = (
        (VALIDATION_START_UTC.to_pydatetime(), VALIDATION_END_UTC.to_pydatetime())
        if int(comp_row["n_origins"]) == VALIDATION_ROWS
        else None
    )
    val_metrics = _build_validation_metrics_record(
        row=comp_row,
        val_range_utc=val_range_utc,
        report_rel_path="reports/phase4/model_family_comparison.csv",
    )

    test_row = _lookup_unique_report_row(
        test_overall_df,
        target="uv_index",
        family="baseline",
        model="seasonal_naive_24h",
        report_name="test_evaluation_overall.csv",
    )
    if test_row is None:
        raise RegistryValidationError(
            "Expected UV seasonal_naive_24h row in test_evaluation_overall.csv."
        )
    test_metrics = _build_test_metrics_record(
        row=test_row,
        test_horizon_df=test_horizon_df,
        target="uv_index",
        family="baseline",
        model="seasonal_naive_24h",
        report_rel_path="reports/phase4/test_evaluation_overall.csv",
    )

    raw_sel = str(comp_row["selection_status"])
    if raw_sel not in _SELECTION_ROLE_MAP:
        raise RegistryValidationError(
            f"Unknown selection_status '{raw_sel}' for UV seasonal_naive_24h benchmark."
        )

    return ModelVersionRecord(
        model_name=make_canonical_model_name("uv_index", ModelFamily.BASELINE, "seasonal_naive_24h"),
        version=INITIAL_VERSION,
        target="uv_index",
        model_family=ModelFamily.BASELINE,
        estimator_type="SeasonalNaive24h",
        artifacts=(),
        metadata_paths=(),
        training_config={
            "algorithm": "y_hat(t0 + h) = y(t0 + h - 24h) for h in 1..24",
            "implementation": "agentweather.models.baselines.predict_seasonal_naive",
            "source_time_constraint": "source_time <= origin_time (leakage-free)",
            "target_transform": "none",
            "inverse_transform": "none",
            "post_processing": "none",
            "uses_94_ml_feature_schema": False,
        },
        feature_schema=None,
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        package_versions=runtime_pkgs,
        lineage=LineageRecord(
            source_commit=PHASE4_SOURCE_COMMIT,
            source_phase="phase4_step1_baseline",
            selection_report_path="reports/phase4/candidate_selection_report.md",
            test_report_path="reports/phase4/final_test_evaluation_report.md",
            notes="Algorithmic baseline benchmark without serialized .joblib artifacts or 94-feature ML schema.",
        ),
        status=RegistryStatus.CANDIDATE,
        selection_role=_SELECTION_ROLE_MAP[raw_sel],
        source_model_name="seasonal_naive_24h",
        description="Algorithmic 24-hour seasonal-naive benchmark for uv_index (no serialized artifacts).",
    )


def build_phase4_registry_records(
    *,
    project_root: Path = PROJECT_ROOT,
    models_phase4_dir: Path | None = None,
    reports_phase4_dir: Path | None = None,
    enforce_expected_counts: bool = True,
) -> list[ModelVersionRecord]:
    """Discover, validate, and construct all Phase 4 ``ModelVersionRecord`` entries read-only."""
    resolved_root = Path(project_root).resolve()
    models_dir = (
        Path(models_phase4_dir).resolve()
        if models_phase4_dir is not None
        else (resolved_root / "models" / "phase4").resolve()
    )
    reports_dir = (
        Path(reports_phase4_dir).resolve()
        if reports_phase4_dir is not None
        else (resolved_root / "reports" / "phase4").resolve()
    )

    linear_dir = models_dir / "linear"
    tree_dir = models_dir / "tree"
    if not linear_dir.is_dir():
        raise FileNotFoundError(f"Missing Phase 4 linear models directory: {linear_dir}")
    if not tree_dir.is_dir():
        raise FileNotFoundError(f"Missing Phase 4 tree models directory: {tree_dir}")

    reports = _load_required_reports(reports_dir)
    family_comp_df = reports["model_family_comparison"]
    linear_overall_df = reports["linear_validation_overall"]
    tree_overall_df = reports["tree_validation_overall"]
    baseline_overall_df = reports["validation_baseline_overall"]
    test_overall_df = reports["test_evaluation_overall"]
    test_horizon_df = reports["test_evaluation_by_horizon"]

    linear_meta_paths = sorted(linear_dir.rglob("*_metadata.json"))
    tree_meta_paths = sorted(tree_dir.rglob("*_metadata.json"))
    runtime_pkgs = _runtime_package_versions()

    linear_records = [
        _normalize_linear_entry(
            meta_path=p,
            project_root=resolved_root,
            family_comp_df=family_comp_df,
            linear_overall_df=linear_overall_df,
            test_overall_df=test_overall_df,
            test_horizon_df=test_horizon_df,
            runtime_pkgs=runtime_pkgs,
        )
        for p in linear_meta_paths
    ]
    tree_records = _normalize_tree_entries(
        tree_meta_paths=tree_meta_paths,
        project_root=resolved_root,
        family_comp_df=family_comp_df,
        tree_overall_df=tree_overall_df,
        test_overall_df=test_overall_df,
        test_horizon_df=test_horizon_df,
    )
    uv_benchmark_record = _build_uv_seasonal_naive_benchmark_entry(
        family_comp_df=family_comp_df,
        baseline_overall_df=baseline_overall_df,
        test_overall_df=test_overall_df,
        test_horizon_df=test_horizon_df,
        runtime_pkgs=runtime_pkgs,
    )

    all_records = [*linear_records, *tree_records, uv_benchmark_record]

    # Verify every report model maps unambiguously to constructed registry entries
    constructed_keys = {
        (r.target, r.model_family.value, r.source_model_name): r for r in all_records
    }
    for row in linear_overall_df.itertuples(index=False):
        if (row.target, "linear", row.model) not in constructed_keys:
            raise RegistryValidationError(
                f"Linear report model ({row.target}, {row.model}) missing from discovered inventory."
            )
    for row in tree_overall_df.itertuples(index=False):
        if (row.target, "tree", row.model) not in constructed_keys:
            raise RegistryValidationError(
                f"Tree report model ({row.target}, {row.model}) missing from discovered inventory."
            )
    for row in test_overall_df.itertuples(index=False):
        if (row.target, row.family, row.model) not in constructed_keys:
            raise RegistryValidationError(
                f"Test report model ({row.target}, {row.family}, {row.model}) missing from inventory."
            )

    total_artifacts = sum(len(r.artifacts) for r in all_records)
    if enforce_expected_counts:
        if len(linear_records) != EXPECTED_LINEAR_COUNT:
            raise RegistryValidationError(
                f"Expected {EXPECTED_LINEAR_COUNT} linear models, discovered {len(linear_records)}."
            )
        if len(tree_records) != EXPECTED_TREE_COUNT:
            raise RegistryValidationError(
                f"Expected {EXPECTED_TREE_COUNT} tree models, discovered {len(tree_records)}."
            )
        if len(all_records) != EXPECTED_LOGICAL_MODEL_COUNT:
            raise RegistryValidationError(
                f"Expected {EXPECTED_LOGICAL_MODEL_COUNT} logical models, discovered {len(all_records)}."
            )
        if total_artifacts != EXPECTED_ARTIFACT_COUNT:
            raise RegistryValidationError(
                f"Expected {EXPECTED_ARTIFACT_COUNT} serialized artifacts, discovered {total_artifacts}."
            )

    return all_records


def _semantic_record_payload(record: ModelVersionRecord) -> dict[str, Any]:
    """Return deterministic comparison dict omitting volatile ``created_at_utc``."""
    payload = record.to_dict()
    payload.pop("created_at_utc", None)
    return payload


def import_phase4_models(
    backend: ModelRegistryBackend | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
    models_phase4_dir: Path | None = None,
    reports_phase4_dir: Path | None = None,
    dry_run: bool = False,
    enforce_expected_counts: bool = True,
) -> ImportSummary:
    """Idempotently import all Phase 4 models into ``backend`` without altering existing entries."""
    resolved_root = Path(project_root).resolve()
    registry = (
        backend
        if backend is not None
        else LocalFilesystemRegistryBackend(project_root=resolved_root)
    )

    proposed_records = build_phase4_registry_records(
        project_root=resolved_root,
        models_phase4_dir=models_phase4_dir,
        reports_phase4_dir=reports_phase4_dir,
        enforce_expected_counts=enforce_expected_counts,
    )

    existing_map = {
        (rec.model_name, rec.version): rec for rec in registry.list_versions()
    }

    to_register: list[ModelVersionRecord] = []
    skipped_names: list[str] = []

    for proposed in proposed_records:
        key = (proposed.model_name, proposed.version)
        existing = existing_map.get(key)
        if existing is None:
            to_register.append(proposed)
            continue

        assert_test_metrics_immutable(existing, proposed)
        if _semantic_record_payload(existing) != _semantic_record_payload(proposed):
            raise DuplicateVersionError(
                f"Conflicting existing registry entry for '{proposed.model_name}' v{proposed.version}; "
                "refusing to overwrite."
            )
        skipped_names.append(proposed.model_name)

    registered_names: list[str] = []
    if not dry_run:
        for rec in to_register:
            registry.register_version(rec)
            registered_names.append(rec.model_name)
    else:
        registered_names = [rec.model_name for rec in to_register]

    linear_count = sum(1 for r in proposed_records if r.model_family == ModelFamily.LINEAR)
    tree_count = sum(1 for r in proposed_records if r.model_family == ModelFamily.TREE)
    baseline_count = sum(1 for r in proposed_records if r.model_family == ModelFamily.BASELINE)
    artifact_count = sum(len(r.artifacts) for r in proposed_records)

    return ImportSummary(
        discovered_linear_count=linear_count,
        discovered_tree_count=tree_count,
        discovered_baseline_count=baseline_count,
        discovered_logical_count=len(proposed_records),
        discovered_artifact_count=artifact_count,
        registered_count=len(registered_names),
        skipped_existing_count=len(skipped_names),
        dry_run=dry_run,
        registered_models=tuple(registered_names),
        skipped_models=tuple(skipped_names),
    )
