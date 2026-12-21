"""Typed, validated data structures for the AgentWeather Model Registry."""

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
import math
import re
from typing import Any

from agentweather.models.config import TARGETS

ALLOWED_TARGETS: tuple[str, ...] = tuple(TARGETS)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")


class RegistryValidationError(ValueError):
    """Raised when a registry record or field fails schema validation."""


class TestMetricsImmutableError(ValueError):
    """Raised when attempting to replace or alter read-only final test metrics."""


class DuplicateVersionError(ValueError):
    """Raised when registering an already-existing ``(model_name, version)``."""


class ModelNotFoundError(KeyError):
    """Raised when a requested model name, version, or target entry does not exist."""


class ArtifactIntegrityError(ValueError):
    """Raised when a serialized artifact fails existence or SHA-256 verification."""


class RegistryStatus(str, Enum):
    """Governance lifecycle state of a registered model version."""

    CANDIDATE = "candidate"
    APPROVED = "approved"
    ARCHIVED = "archived"


class ModelFamily(str, Enum):
    """Supported model families in AgentWeather."""

    BASELINE = "baseline"
    LINEAR = "linear"
    TREE = "tree"


class SelectionRole(str, Enum):
    """Explicit candidate selection role from Phase 4 validation governance."""

    PRIMARY = "primary"
    CO_CANDIDATE = "co_candidate"
    BENCHMARK_MAE_CONTENDER = "benchmark_mae_contender"
    REFERENCE = "reference"


def _require_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that ``value`` is a non-blank string and return stripped value."""
    if not isinstance(value, str) or not value.strip():
        raise RegistryValidationError(f"'{field_name}' must be a non-empty string.")
    return value.strip()


def _require_utc_datetime(value: Any, field_name: str) -> datetime:
    """Validate that ``value`` is a timezone-aware UTC datetime."""
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise RegistryValidationError(f"'{field_name}' must be a UTC-aware datetime or ISO string.")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RegistryValidationError(f"'{field_name}' must be timezone-aware in UTC, got naive datetime.")
    if parsed.utcoffset() != timedelta(0):
        raise RegistryValidationError(
            f"'{field_name}' must have UTC offset +00:00, got {parsed.utcoffset()}."
        )
    return parsed.astimezone(timezone.utc)


def _coerce_enum(value: Any, enum_cls: type[Enum], field_name: str) -> Any:
    """Coerce a string or Enum member into ``enum_cls`` with clear error reporting."""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError as exc:
            allowed = ", ".join(m.value for m in enum_cls)
            raise RegistryValidationError(
                f"Invalid '{field_name}' value '{value}'. Allowed: {allowed}."
            ) from exc
    allowed = ", ".join(m.value for m in enum_cls)
    raise RegistryValidationError(
        f"'{field_name}' must be a valid {enum_cls.__name__} ({allowed}), got {type(value).__name__}."
    )


def validate_semver(version: str) -> tuple[int, int, int]:
    """Validate ``MAJOR.MINOR.PATCH`` version string and return numeric tuple."""
    clean = _require_non_empty_str(version, "version")
    if not _VERSION_RE.match(clean):
        raise RegistryValidationError(
            f"Version '{version}' must follow semantic format MAJOR.MINOR.PATCH (e.g. '1.0.0')."
        )
    major, minor, patch = (int(part) for part in clean.split("."))
    return major, minor, patch


@dataclass(frozen=True)
class ArtifactRecord:
    """Metadata and integrity hash for one serialized artifact file."""

    artifact_path: str
    component: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        clean_path = _require_non_empty_str(self.artifact_path, "artifact_path")
        clean_comp = _require_non_empty_str(self.component, "component")
        clean_sha = _require_non_empty_str(self.sha256, "sha256").lower()
        if not _SHA256_RE.match(clean_sha):
            raise RegistryValidationError(
                f"'sha256' for component '{clean_comp}' must be a 64-character hex digest."
            )
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise RegistryValidationError(
                f"'size_bytes' for component '{clean_comp}' must be a non-negative integer."
            )
        object.__setattr__(self, "artifact_path", clean_path)
        object.__setattr__(self, "component", clean_comp)
        object.__setattr__(self, "sha256", clean_sha)

    def to_dict(self) -> dict[str, Any]:
        """Serialize artifact record to JSON-compatible dictionary."""
        return {
            "artifact_path": self.artifact_path,
            "component": self.component,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ArtifactRecord":
        """Reconstruct validated ``ArtifactRecord`` from dictionary."""
        return cls(
            artifact_path=payload["artifact_path"],
            component=payload["component"],
            sha256=payload["sha256"],
            size_bytes=payload["size_bytes"],
        )


@dataclass(frozen=True)
class FeatureSchemaSpec:
    """Ordered input feature contract and time/horizon conventions for ML models."""

    n_features: int
    feature_columns: tuple[str, ...]
    origin_time_timezone: str = "UTC"
    target_time_timezone: str = "Asia/Karachi"
    horizon_min: int = 1
    horizon_max: int = 24
    architecture: str = "horizon_conditioned_long_format"

    def __post_init__(self) -> None:
        if isinstance(self.n_features, bool) or not isinstance(self.n_features, int) or self.n_features <= 0:
            raise RegistryValidationError("'n_features' must be a positive integer.")

        if isinstance(self.feature_columns, (str, bytes)) or not hasattr(self.feature_columns, "__iter__"):
            raise RegistryValidationError("'feature_columns' must be an ordered sequence of strings.")
        cols = tuple(_require_non_empty_str(col, "feature_columns[]") for col in self.feature_columns)
        if not cols:
            raise RegistryValidationError("'feature_columns' cannot be empty.")
        if len(cols) != self.n_features:
            raise RegistryValidationError(
                f"'n_features' ({self.n_features}) does not match len(feature_columns) ({len(cols)})."
            )
        if len(set(cols)) != len(cols):
            raise RegistryValidationError("'feature_columns' contains duplicate feature names.")

        origin_tz = _require_non_empty_str(self.origin_time_timezone, "origin_time_timezone")
        target_tz = _require_non_empty_str(self.target_time_timezone, "target_time_timezone")
        arch = _require_non_empty_str(self.architecture, "architecture")

        if (
            isinstance(self.horizon_min, bool)
            or isinstance(self.horizon_max, bool)
            or not isinstance(self.horizon_min, int)
            or not isinstance(self.horizon_max, int)
            or self.horizon_min < 1
            or self.horizon_max < self.horizon_min
        ):
            raise RegistryValidationError("'horizon_min' and 'horizon_max' must satisfy 1 <= horizon_min <= horizon_max.")

        object.__setattr__(self, "feature_columns", cols)
        object.__setattr__(self, "origin_time_timezone", origin_tz)
        object.__setattr__(self, "target_time_timezone", target_tz)
        object.__setattr__(self, "architecture", arch)

    def to_dict(self) -> dict[str, Any]:
        """Serialize feature schema specification to dictionary."""
        return {
            "n_features": self.n_features,
            "feature_columns": list(self.feature_columns),
            "origin_time_timezone": self.origin_time_timezone,
            "target_time_timezone": self.target_time_timezone,
            "horizon_min": self.horizon_min,
            "horizon_max": self.horizon_max,
            "architecture": self.architecture,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureSchemaSpec":
        """Reconstruct validated ``FeatureSchemaSpec`` from dictionary."""
        return cls(
            n_features=payload["n_features"],
            feature_columns=tuple(payload["feature_columns"]),
            origin_time_timezone=payload.get("origin_time_timezone", "UTC"),
            target_time_timezone=payload.get("target_time_timezone", "Asia/Karachi"),
            horizon_min=payload.get("horizon_min", 1),
            horizon_max=payload.get("horizon_max", 24),
            architecture=payload.get("architecture", "horizon_conditioned_long_format"),
        )


@dataclass(frozen=True)
class EvaluationMetricsRecord:
    """Validation or read-only final test evaluation metrics for one model version."""

    split: str
    metrics: dict[str, float]
    n_origins: int | None = None
    n_horizons: int | None = None
    origin_range_utc: tuple[datetime, datetime] | None = None
    evaluated_at_utc: datetime | None = None
    read_only: bool = False
    report_path: str | None = None

    def __post_init__(self) -> None:
        clean_split = _require_non_empty_str(self.split, "split").lower()
        if clean_split not in {"validation", "test"}:
            raise RegistryValidationError("'split' must be 'validation' or 'test'.")

        if clean_split == "test" and not self.read_only:
            object.__setattr__(self, "read_only", True)

        if not isinstance(self.metrics, dict) or not self.metrics:
            raise RegistryValidationError("'metrics' must be a non-empty dictionary.")

        clean_metrics: dict[str, float] = {}
        for k, v in self.metrics.items():
            key = _require_non_empty_str(k, "metrics key")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise RegistryValidationError(f"Metric '{key}' must be numeric, got {type(v).__name__}.")
            num = float(v)
            if not math.isfinite(num):
                raise RegistryValidationError(f"Metric '{key}' must be finite, got {num}.")
            clean_metrics[key] = num

        for count_name in ("n_origins", "n_horizons"):
            cval = getattr(self, count_name)
            if cval is not None:
                if isinstance(cval, bool) or not isinstance(cval, int) or cval <= 0:
                    raise RegistryValidationError(f"'{count_name}' must be a positive integer when provided.")

        if self.origin_range_utc is not None:
            if not isinstance(self.origin_range_utc, (tuple, list)) or len(self.origin_range_utc) != 2:
                raise RegistryValidationError("'origin_range_utc' must be a (start, end) pair.")
            start_dt = _require_utc_datetime(self.origin_range_utc[0], "origin_range_utc[0]")
            end_dt = _require_utc_datetime(self.origin_range_utc[1], "origin_range_utc[1]")
            if end_dt < start_dt:
                raise RegistryValidationError("'origin_range_utc' end cannot precede start.")
            object.__setattr__(self, "origin_range_utc", (start_dt, end_dt))

        if self.evaluated_at_utc is not None:
            object.__setattr__(
                self,
                "evaluated_at_utc",
                _require_utc_datetime(self.evaluated_at_utc, "evaluated_at_utc"),
            )

        if self.report_path is not None:
            object.__setattr__(self, "report_path", _require_non_empty_str(self.report_path, "report_path"))

        object.__setattr__(self, "split", clean_split)
        object.__setattr__(self, "metrics", clean_metrics)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics record to JSON-compatible dictionary."""
        return {
            "split": self.split,
            "metrics": dict(self.metrics),
            "n_origins": self.n_origins,
            "n_horizons": self.n_horizons,
            "origin_range_utc": (
                [self.origin_range_utc[0].isoformat(), self.origin_range_utc[1].isoformat()]
                if self.origin_range_utc is not None
                else None
            ),
            "evaluated_at_utc": (
                self.evaluated_at_utc.isoformat() if self.evaluated_at_utc is not None else None
            ),
            "read_only": self.read_only,
            "report_path": self.report_path,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvaluationMetricsRecord":
        """Reconstruct validated ``EvaluationMetricsRecord`` from dictionary."""
        raw_range = payload.get("origin_range_utc")
        range_tuple = tuple(raw_range) if raw_range is not None else None
        return cls(
            split=payload["split"],
            metrics=dict(payload["metrics"]),
            n_origins=payload.get("n_origins"),
            n_horizons=payload.get("n_horizons"),
            origin_range_utc=range_tuple,  # type: ignore[arg-type]
            evaluated_at_utc=payload.get("evaluated_at_utc"),
            read_only=bool(payload.get("read_only", payload["split"] == "test")),
            report_path=payload.get("report_path"),
        )


@dataclass(frozen=True)
class StatusTransitionRecord:
    """Audit entry capturing a governance status change in lineage."""

    from_status: RegistryStatus | None
    to_status: RegistryStatus
    changed_at_utc: datetime
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.from_status is not None:
            object.__setattr__(
                self,
                "from_status",
                _coerce_enum(self.from_status, RegistryStatus, "from_status"),
            )
        object.__setattr__(self, "to_status", _coerce_enum(self.to_status, RegistryStatus, "to_status"))
        object.__setattr__(self, "changed_at_utc", _require_utc_datetime(self.changed_at_utc, "changed_at_utc"))
        if self.reason is not None:
            object.__setattr__(self, "reason", _require_non_empty_str(self.reason, "reason"))

    def to_dict(self) -> dict[str, Any]:
        """Serialize transition entry to dictionary."""
        return {
            "from_status": self.from_status.value if self.from_status is not None else None,
            "to_status": self.to_status.value,
            "changed_at_utc": self.changed_at_utc.isoformat(),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StatusTransitionRecord":
        """Reconstruct ``StatusTransitionRecord`` from dictionary."""
        return cls(
            from_status=payload.get("from_status"),
            to_status=payload["to_status"],
            changed_at_utc=payload["changed_at_utc"],
            reason=payload.get("reason"),
        )


@dataclass(frozen=True)
class LineageRecord:
    """Provenance, parent version, and status history for a model version."""

    parent_version: str | None = None
    source_commit: str | None = None
    source_phase: str | None = None
    selection_report_path: str | None = None
    test_report_path: str | None = None
    status_history: tuple[StatusTransitionRecord, ...] = ()
    notes: str | None = None

    def __post_init__(self) -> None:
        if self.parent_version is not None:
            validate_semver(self.parent_version)
            object.__setattr__(self, "parent_version", self.parent_version.strip())
        for opt_field in ("source_commit", "source_phase", "selection_report_path", "test_report_path", "notes"):
            val = getattr(self, opt_field)
            if val is not None:
                object.__setattr__(self, opt_field, _require_non_empty_str(val, opt_field))
        object.__setattr__(self, "status_history", tuple(self.status_history))

    def to_dict(self) -> dict[str, Any]:
        """Serialize lineage record to dictionary."""
        return {
            "parent_version": self.parent_version,
            "source_commit": self.source_commit,
            "source_phase": self.source_phase,
            "selection_report_path": self.selection_report_path,
            "test_report_path": self.test_report_path,
            "status_history": [entry.to_dict() for entry in self.status_history],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LineageRecord":
        """Reconstruct ``LineageRecord`` from dictionary."""
        history = tuple(
            StatusTransitionRecord.from_dict(item) for item in payload.get("status_history", ())
        )
        return cls(
            parent_version=payload.get("parent_version"),
            source_commit=payload.get("source_commit"),
            source_phase=payload.get("source_phase"),
            selection_report_path=payload.get("selection_report_path"),
            test_report_path=payload.get("test_report_path"),
            status_history=history,
            notes=payload.get("notes"),
        )


@dataclass(frozen=True)
class ModelVersionRecord:
    """Canonical immutable-metrics specification for one versioned registry entry."""

    model_name: str
    version: str
    target: str
    model_family: ModelFamily
    estimator_type: str
    artifacts: tuple[ArtifactRecord, ...] = ()
    metadata_paths: tuple[str, ...] = ()
    training_config: dict[str, Any] = field(default_factory=dict)
    feature_schema: FeatureSchemaSpec | None = None
    validation_metrics: EvaluationMetricsRecord | None = None
    test_metrics: EvaluationMetricsRecord | None = None
    package_versions: dict[str, str] = field(default_factory=dict)
    created_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    lineage: LineageRecord = field(default_factory=LineageRecord)
    status: RegistryStatus = RegistryStatus.CANDIDATE
    selection_role: SelectionRole | None = None
    source_model_name: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        clean_name = _require_non_empty_str(self.model_name, "model_name")
        validate_semver(self.version)
        clean_version = self.version.strip()

        clean_target = _require_non_empty_str(self.target, "target")
        if clean_target not in ALLOWED_TARGETS:
            raise RegistryValidationError(
                f"Unsupported forecast target '{clean_target}'. Allowed: {', '.join(ALLOWED_TARGETS)}."
            )

        family = _coerce_enum(self.model_family, ModelFamily, "model_family")
        clean_estimator = _require_non_empty_str(self.estimator_type, "estimator_type")
        status_enum = _coerce_enum(self.status, RegistryStatus, "status")

        role_enum: SelectionRole | None = None
        if self.selection_role is not None:
            role_enum = _coerce_enum(self.selection_role, SelectionRole, "selection_role")

        artifacts_tuple = tuple(self.artifacts)
        if not artifacts_tuple and family != ModelFamily.BASELINE:
            raise RegistryValidationError(
                f"Model '{clean_name}' ({family.value}) requires at least one ArtifactRecord; "
                "only baseline algorithmic models may have zero serialized artifacts."
            )

        components = [art.component for art in artifacts_tuple]
        if len(set(components)) != len(components):
            raise RegistryValidationError(
                f"Duplicate artifact component names in '{clean_name}' v{clean_version}."
            )

        meta_tuple = tuple(_require_non_empty_str(p, "metadata_paths[]") for p in self.metadata_paths)

        if not isinstance(self.training_config, dict):
            raise RegistryValidationError("'training_config' must be a dictionary.")
        if not isinstance(self.package_versions, dict):
            raise RegistryValidationError("'package_versions' must be a dictionary.")
        clean_pkg = {
            _require_non_empty_str(k, "package_versions key"): _require_non_empty_str(
                str(v), f"package_versions[{k}]"
            )
            for k, v in self.package_versions.items()
        }

        if self.validation_metrics is not None:
            if not isinstance(self.validation_metrics, EvaluationMetricsRecord):
                raise RegistryValidationError("'validation_metrics' must be EvaluationMetricsRecord or None.")
            if self.validation_metrics.split != "validation":
                raise RegistryValidationError("'validation_metrics.split' must equal 'validation'.")

        if self.test_metrics is not None:
            if not isinstance(self.test_metrics, EvaluationMetricsRecord):
                raise RegistryValidationError("'test_metrics' must be EvaluationMetricsRecord or None.")
            if self.test_metrics.split != "test" or not self.test_metrics.read_only:
                raise RegistryValidationError("'test_metrics' must use split='test' and read_only=True.")

        created_dt = _require_utc_datetime(self.created_at_utc, "created_at_utc")

        if self.source_model_name is not None:
            object.__setattr__(
                self,
                "source_model_name",
                _require_non_empty_str(self.source_model_name, "source_model_name"),
            )

        object.__setattr__(self, "model_name", clean_name)
        object.__setattr__(self, "version", clean_version)
        object.__setattr__(self, "target", clean_target)
        object.__setattr__(self, "model_family", family)
        object.__setattr__(self, "estimator_type", clean_estimator)
        object.__setattr__(self, "artifacts", artifacts_tuple)
        object.__setattr__(self, "metadata_paths", meta_tuple)
        object.__setattr__(self, "training_config", dict(self.training_config))
        object.__setattr__(self, "package_versions", clean_pkg)
        object.__setattr__(self, "created_at_utc", created_dt)
        object.__setattr__(self, "status", status_enum)
        object.__setattr__(self, "selection_role", role_enum)

    @property
    def is_algorithmic_baseline(self) -> bool:
        """Return True when the entry has no serialized `.joblib` artifacts."""
        return len(self.artifacts) == 0 and self.model_family == ModelFamily.BASELINE

    @property
    def artifact_checksums(self) -> dict[str, str]:
        """Return mapping from artifact component name to SHA-256 hex digest."""
        return {art.component: art.sha256 for art in self.artifacts}

    def with_status(
        self,
        new_status: RegistryStatus | str,
        *,
        reason: str | None = None,
        changed_at_utc: datetime | None = None,
    ) -> "ModelVersionRecord":
        """Return a new record with updated governance status and appended lineage entry."""
        target_status = _coerce_enum(new_status, RegistryStatus, "status")
        ts = _require_utc_datetime(changed_at_utc or datetime.now(timezone.utc), "changed_at_utc")
        transition = StatusTransitionRecord(
            from_status=self.status,
            to_status=target_status,
            changed_at_utc=ts,
            reason=reason,
        )
        updated_lineage = replace(
            self.lineage,
            status_history=(*self.lineage.status_history, transition),
        )
        return replace(self, status=target_status, lineage=updated_lineage)

    def with_test_metrics(self, test_metrics: EvaluationMetricsRecord) -> "ModelVersionRecord":
        """Attach one-time read-only test metrics; reject overwriting existing records."""
        if self.test_metrics is not None:
            raise TestMetricsImmutableError(
                f"Cannot replace already-recorded test_metrics for '{self.model_name}' v{self.version}."
            )
        if not isinstance(test_metrics, EvaluationMetricsRecord) or test_metrics.split != "test":
            raise RegistryValidationError("'test_metrics' must be an EvaluationMetricsRecord with split='test'.")
        locked = replace(test_metrics, read_only=True)
        return replace(self, test_metrics=locked)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete model version record to JSON-compatible dictionary."""
        return {
            "model_name": self.model_name,
            "version": self.version,
            "target": self.target,
            "model_family": self.model_family.value,
            "estimator_type": self.estimator_type,
            "artifacts": [art.to_dict() for art in self.artifacts],
            "metadata_paths": list(self.metadata_paths),
            "training_config": dict(self.training_config),
            "feature_schema": self.feature_schema.to_dict() if self.feature_schema is not None else None,
            "validation_metrics": (
                self.validation_metrics.to_dict() if self.validation_metrics is not None else None
            ),
            "test_metrics": self.test_metrics.to_dict() if self.test_metrics is not None else None,
            "package_versions": dict(self.package_versions),
            "created_at_utc": self.created_at_utc.isoformat(),
            "artifact_checksums": self.artifact_checksums,
            "status": self.status.value,
            "selection_role": self.selection_role.value if self.selection_role is not None else None,
            "lineage": self.lineage.to_dict(),
            "source_model_name": self.source_model_name,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ModelVersionRecord":
        """Reconstruct validated ``ModelVersionRecord`` from dictionary."""
        artifacts = tuple(ArtifactRecord.from_dict(item) for item in payload.get("artifacts", ()))
        raw_schema = payload.get("feature_schema")
        raw_val = payload.get("validation_metrics")
        raw_test = payload.get("test_metrics")
        raw_lineage = payload.get("lineage")
        return cls(
            model_name=payload["model_name"],
            version=payload["version"],
            target=payload["target"],
            model_family=payload["model_family"],
            estimator_type=payload["estimator_type"],
            artifacts=artifacts,
            metadata_paths=tuple(payload.get("metadata_paths", ())),
            training_config=dict(payload.get("training_config", {})),
            feature_schema=FeatureSchemaSpec.from_dict(raw_schema) if raw_schema is not None else None,
            validation_metrics=(
                EvaluationMetricsRecord.from_dict(raw_val) if raw_val is not None else None
            ),
            test_metrics=EvaluationMetricsRecord.from_dict(raw_test) if raw_test is not None else None,
            package_versions=dict(payload.get("package_versions", {})),
            created_at_utc=payload["created_at_utc"],
            lineage=LineageRecord.from_dict(raw_lineage) if raw_lineage is not None else LineageRecord(),
            status=payload.get("status", RegistryStatus.CANDIDATE),
            selection_role=payload.get("selection_role"),
            source_model_name=payload.get("source_model_name"),
            description=payload.get("description", ""),
        )


@dataclass(frozen=True)
class LoadedModelBundle:
    """Typed return payload when loading a registered model version for inference."""

    record: ModelVersionRecord
    estimators: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected_components = {art.component for art in self.record.artifacts}
        loaded_components = set(self.estimators.keys())
        if expected_components != loaded_components:
            raise ArtifactIntegrityError(
                f"Loaded estimator components {sorted(loaded_components)} do not match "
                f"registered artifact components {sorted(expected_components)} for "
                f"'{self.record.model_name}' v{self.record.version}."
            )


def assert_test_metrics_immutable(
    existing: ModelVersionRecord,
    updated: ModelVersionRecord,
) -> None:
    """Reject any registry update that attempts to replace existing test metrics."""
    if existing.test_metrics is not None and updated.test_metrics != existing.test_metrics:
        raise TestMetricsImmutableError(
            f"Final test metrics for '{existing.model_name}' v{existing.version} are read-only "
            "and cannot be replaced or removed."
        )
