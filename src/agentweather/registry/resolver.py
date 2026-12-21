"""Backend-independent runtime model resolver for forecasting agents."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agentweather.models.config import HORIZON_FEATURE_COLUMNS
from agentweather.registry.base import ModelRegistryBackend
from agentweather.registry.schema import (
    ALLOWED_TARGETS,
    ArtifactIntegrityError,
    EvaluationMetricsRecord,
    FeatureSchemaSpec,
    LoadedModelBundle,
    ModelFamily,
    ModelNotFoundError,
    ModelVersionRecord,
    RegistryStatus,
    RegistryValidationError,
    SelectionRole,
)


class NoApprovedModelError(ModelNotFoundError):
    """Raised when a target has zero explicitly approved models in the registry."""


class AmbiguousApprovedModelError(RegistryValidationError):
    """Raised when a target has multiple simultaneously approved models."""


@dataclass(frozen=True)
class ResolvedModel:
    """Resolved production model payload ready for forecasting execution."""

    target: str
    record: ModelVersionRecord
    estimators: dict[str, Any]
    is_composite_wind: bool
    is_algorithmic_baseline: bool

    @property
    def model_name(self) -> str:
        """Canonical registry model name."""
        return self.record.model_name

    @property
    def version(self) -> str:
        """Resolved semantic version string."""
        return self.record.version

    @property
    def feature_schema(self) -> FeatureSchemaSpec | None:
        """Ordered input feature specification (94 features for Phase 4 ML, None for baseline)."""
        return self.record.feature_schema

    @property
    def training_config(self) -> dict[str, Any]:
        """Training/post-processing configuration (transforms, clipping, baseline rule)."""
        return self.record.training_config

    @property
    def validation_metrics(self) -> EvaluationMetricsRecord | None:
        """Validation evaluation metrics recorded for this model version."""
        return self.record.validation_metrics

    @property
    def test_metrics(self) -> EvaluationMetricsRecord | None:
        """Read-only final audit test metrics if present (never used for selection)."""
        return self.record.test_metrics

    def get_estimator(self, component: str = "primary") -> Any:
        """Return loaded estimator for ``component`` (or fail clearly for baselines/missing keys)."""
        if self.is_algorithmic_baseline:
            raise ModelNotFoundError(
                f"Resolved algorithmic baseline '{self.model_name}' v{self.version} has no "
                "serialized estimator object; use training_config['implementation']."
            )
        if component not in self.estimators:
            available = sorted(self.estimators.keys())
            raise ModelNotFoundError(
                f"Estimator component '{component}' not found in '{self.model_name}' v{self.version}. "
                f"Available components: {available}"
            )
        return self.estimators[component]

    def to_summary(self) -> dict[str, Any]:
        """Return lightweight serializable summary for agent observability/logging."""
        return {
            "target": self.target,
            "model_name": self.record.model_name,
            "version": self.record.version,
            "model_family": self.record.model_family.value,
            "estimator_type": self.record.estimator_type,
            "status": self.record.status.value,
            "selection_role": (
                self.record.selection_role.value if self.record.selection_role else None
            ),
            "is_composite_wind": self.is_composite_wind,
            "is_algorithmic_baseline": self.is_algorithmic_baseline,
            "estimator_components": sorted(self.estimators.keys()),
            "n_features": self.record.feature_schema.n_features if self.record.feature_schema else None,
        }


def _validate_resolved_record_invariants(target: str, record: ModelVersionRecord) -> tuple[bool, bool]:
    """Validate status, composite wind components, baseline shape, and 94-feature preservation."""
    if record.target != target:
        raise RegistryValidationError(
            f"Backend returned model '{record.model_name}' for target '{record.target}' "
            f"while resolving '{target}'."
        )
    if record.status != RegistryStatus.APPROVED:
        raise NoApprovedModelError(
            f"Model '{record.model_name}' v{record.version} has status '{record.status.value}', "
            "not 'approved'. Candidate and archived models cannot be used in production resolution."
        )

    is_baseline = record.is_algorithmic_baseline
    if is_baseline:
        if record.artifacts:
            raise ArtifactIntegrityError(
                f"Algorithmic baseline '{record.model_name}' unexpectedly lists serialized artifacts."
            )
    else:
        if not record.artifacts:
            raise ArtifactIntegrityError(
                f"ML model '{record.model_name}' v{record.version} has no registered artifacts."
            )
        if (
            record.feature_schema is not None
            and record.feature_schema.n_features == len(HORIZON_FEATURE_COLUMNS)
            and list(record.feature_schema.feature_columns) != HORIZON_FEATURE_COLUMNS
        ):
            raise RegistryValidationError(
                f"94-feature schema order mismatch in '{record.model_name}' v{record.version}."
            )

    is_composite_wind = (
        target == "wind_direction_10m"
        and record.model_family == ModelFamily.TREE
        and {art.component for art in record.artifacts} == {"sin", "cos"}
    )
    if target == "wind_direction_10m" and len(record.artifacts) == 2:
        components = {art.component for art in record.artifacts}
        if components != {"sin", "cos"}:
            raise ArtifactIntegrityError(
                f"Composite wind_direction_10m model '{record.model_name}' must contain exact "
                f"components {{'sin', 'cos'}}, got {sorted(components)}."
            )

    return is_composite_wind, is_baseline


class RuntimeModelResolver:
    """Backend-independent resolver returning strictly ``approved`` target models."""

    def __init__(self, backend: ModelRegistryBackend) -> None:
        if not isinstance(backend, ModelRegistryBackend):
            raise TypeError(
                f"Expected a ModelRegistryBackend instance, got {type(backend).__name__}."
            )
        self._backend = backend

    @property
    def backend(self) -> ModelRegistryBackend:
        """Return injected registry backend instance."""
        return self._backend

    def inspect_target_readiness(self, target: str) -> dict[str, Any]:
        """Return read-only governance summary for ``target`` without selecting a winner."""
        if target not in ALLOWED_TARGETS:
            raise RegistryValidationError(
                f"Unsupported forecast target '{target}'. Allowed: {', '.join(ALLOWED_TARGETS)}."
            )
        records = self._backend.list_versions(target=target)
        approved = [r for r in records if r.status == RegistryStatus.APPROVED]
        candidates = [r for r in records if r.status == RegistryStatus.CANDIDATE]
        archived = [r for r in records if r.status == RegistryStatus.ARCHIVED]
        co_candidates = [
            r for r in records if r.selection_role == SelectionRole.CO_CANDIDATE
        ]

        if len(approved) == 1:
            readiness = "ready"
        elif len(approved) == 0:
            readiness = "no_approved_model"
        else:
            readiness = "ambiguous_multiple_approved"

        return {
            "target": target,
            "readiness": readiness,
            "approved_count": len(approved),
            "candidate_count": len(candidates),
            "archived_count": len(archived),
            "co_candidate_count": len(co_candidates),
            "approved_models": [(r.model_name, r.version) for r in approved],
        }

    def resolve_record(self, target: str) -> ModelVersionRecord:
        """Resolve the single explicitly ``approved`` registry record for ``target``."""
        if target not in ALLOWED_TARGETS:
            raise RegistryValidationError(
                f"Unsupported forecast target '{target}'. Allowed: {', '.join(ALLOWED_TARGETS)}."
            )

        active = self._backend.get_active_for_target(target, include_co_candidates=True)
        approved = [rec for rec in active if rec.status == RegistryStatus.APPROVED]

        if not approved:
            all_for_target = self._backend.list_versions(target=target)
            n_cand = sum(1 for r in all_for_target if r.status == RegistryStatus.CANDIDATE)
            n_arch = sum(1 for r in all_for_target if r.status == RegistryStatus.ARCHIVED)
            co_cand_names = [
                f"{r.model_name} v{r.version}"
                for r in all_for_target
                if r.selection_role == SelectionRole.CO_CANDIDATE
            ]
            extra = (
                f" Co-candidates awaiting explicit governance approval: {', '.join(co_cand_names)}."
                if co_cand_names
                else ""
            )
            raise NoApprovedModelError(
                f"No approved production model registered for target '{target}' "
                f"(found candidate={n_cand}, archived={n_arch}).{extra}"
            )

        if len(approved) > 1:
            listed = ", ".join(
                f"{r.model_name} v{r.version} (role={r.selection_role.value if r.selection_role else 'none'})"
                for r in approved
            )
            raise AmbiguousApprovedModelError(
                f"Ambiguous production resolution for target '{target}': found {len(approved)} "
                f"approved models ({listed}). Refusing to pick arbitrarily."
            )

        chosen = approved[0]
        _validate_resolved_record_invariants(target, chosen)
        return chosen

    def resolve(
        self,
        target: str,
        *,
        verify_checksums: bool = True,
    ) -> ResolvedModel:
        """Resolve and load the single explicitly ``approved`` model bundle for ``target``."""
        record = self.resolve_record(target)
        bundle: LoadedModelBundle = self._backend.load_model_bundle(
            record.model_name,
            record.version,
            verify_checksums=verify_checksums,
        )
        is_composite_wind, is_baseline = _validate_resolved_record_invariants(
            target, bundle.record
        )

        if is_composite_wind and set(bundle.estimators.keys()) != {"sin", "cos"}:
            raise ArtifactIntegrityError(
                f"Loaded wind_direction_10m bundle '{record.model_name}' missing sin/cos estimators: "
                f"{sorted(bundle.estimators.keys())}"
            )
        if is_baseline and bundle.estimators:
            raise ArtifactIntegrityError(
                f"Algorithmic baseline '{record.model_name}' returned non-empty estimators."
            )

        return ResolvedModel(
            target=target,
            record=bundle.record,
            estimators=dict(bundle.estimators),
            is_composite_wind=is_composite_wind,
            is_algorithmic_baseline=is_baseline,
        )

    def resolve_all_targets(
        self,
        targets: Sequence[str] = ALLOWED_TARGETS,
        *,
        verify_checksums: bool = True,
    ) -> dict[str, ResolvedModel]:
        """Resolve and load approved production models for every target in ``targets``."""
        return {
            target: self.resolve(target, verify_checksums=verify_checksums)
            for target in targets
        }
