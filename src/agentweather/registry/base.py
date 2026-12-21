"""Backend-independent abstract interface for the AgentWeather Model Registry."""

from abc import ABC, abstractmethod

from agentweather.registry.schema import (
    LoadedModelBundle,
    ModelFamily,
    ModelVersionRecord,
    RegistryStatus,
    SelectionRole,
)


class ModelRegistryBackend(ABC):
    """Abstract contract for Model Registry storage backends (local, Hopsworks, etc.).

    Implementations must preserve separation between validation metrics and
    read-only final test metrics, verify artifact integrity via SHA-256 hashes,
    and avoid auto-promoting candidates or auto-archiving peer models unless
    explicit governance methods are invoked.
    """

    @abstractmethod
    def register_version(self, record: ModelVersionRecord) -> ModelVersionRecord:
        """Persist a new ``(model_name, version)`` entry in the registry.

        Args:
            record: Validated ``ModelVersionRecord`` (typically with ``CANDIDATE`` status).

        Returns:
            The persisted ``ModelVersionRecord``.

        Raises:
            DuplicateVersionError: If ``(record.model_name, record.version)`` already exists.
            RegistryValidationError: If record schema or invariants are invalid.
        """

    @abstractmethod
    def get_version(self, model_name: str, version: str) -> ModelVersionRecord:
        """Retrieve an exact registered model version.

        Args:
            model_name: Canonical registry model name.
            version: Semantic version string (``MAJOR.MINOR.PATCH``).

        Returns:
            Matching ``ModelVersionRecord``.

        Raises:
            ModelNotFoundError: If ``(model_name, version)`` is not registered.
            RegistryValidationError: If ``version`` is malformed.
        """

    @abstractmethod
    def list_versions(
        self,
        target: str | None = None,
        model_name: str | None = None,
        model_family: ModelFamily | str | None = None,
        status: RegistryStatus | str | None = None,
        selection_role: SelectionRole | str | None = None,
    ) -> list[ModelVersionRecord]:
        """List registered versions matching optional filter criteria.

        Args:
            target: Optional forecast target filter (one of ``ALLOWED_TARGETS``).
            model_name: Optional canonical model name filter.
            model_family: Optional ``ModelFamily`` filter.
            status: Optional ``RegistryStatus`` filter.
            selection_role: Optional ``SelectionRole`` filter.

        Returns:
            Deterministically ordered list of matching ``ModelVersionRecord`` items.

        Raises:
            RegistryValidationError: If any filter enum or target name is invalid.
        """

    @abstractmethod
    def get_active_for_target(
        self,
        target: str,
        *,
        include_co_candidates: bool = True,
    ) -> list[ModelVersionRecord]:
        """Return approved (active) registry entries for ``target``.

        Supports returning multiple entries when co-candidates are intentionally
        active simultaneously (for example, ``precipitation`` co-candidates).

        Args:
            target: Forecast target name from ``ALLOWED_TARGETS``.
            include_co_candidates: Whether co-candidate entries with ``APPROVED``
                status are returned alongside primary entries.

        Returns:
            List of ``RegistryStatus.APPROVED`` ``ModelVersionRecord`` objects.

        Raises:
            RegistryValidationError: If ``target`` is not a supported forecast target.
        """

    @abstractmethod
    def promote_version(
        self,
        model_name: str,
        version: str,
        *,
        reason: str | None = None,
    ) -> ModelVersionRecord:
        """Transition a registered version to ``RegistryStatus.APPROVED``.

        Governance rule: Implementations MUST NOT automatically archive other
        candidates or co-candidates for the same target when promoting one
        version; archiving requires explicit calls to ``archive_version``.

        Args:
            model_name: Canonical registry model name.
            version: Semantic version string.
            reason: Optional audit reason recorded in lineage history.

        Returns:
            Updated ``ModelVersionRecord`` with ``APPROVED`` status.

        Raises:
            ModelNotFoundError: If ``(model_name, version)`` does not exist.
        """

    @abstractmethod
    def archive_version(
        self,
        model_name: str,
        version: str,
        *,
        reason: str | None = None,
    ) -> ModelVersionRecord:
        """Transition a registered version to ``RegistryStatus.ARCHIVED``.

        Preserves existing read-only ``test_metrics`` and lineage audit history.

        Args:
            model_name: Canonical registry model name.
            version: Semantic version string.
            reason: Optional audit reason recorded in lineage history.

        Returns:
            Updated ``ModelVersionRecord`` with ``ARCHIVED`` status.

        Raises:
            ModelNotFoundError: If ``(model_name, version)`` does not exist.
        """

    @abstractmethod
    def verify_artifacts(self, model_name: str, version: str) -> bool:
        """Verify existence, file size, and SHA-256 digests of registered artifacts.

        For algorithmic baselines with zero serialized artifacts, returns ``True``.

        Args:
            model_name: Canonical registry model name.
            version: Semantic version string.

        Returns:
            ``True`` when all registered artifacts match recorded checksums and sizes.

        Raises:
            ModelNotFoundError: If ``(model_name, version)`` does not exist.
            FileNotFoundError: If a registered artifact file is missing from storage.
            ArtifactIntegrityError: If SHA-256 digest or file size does not match.
        """

    @abstractmethod
    def load_model_bundle(
        self,
        model_name: str,
        version: str,
        *,
        verify_checksums: bool = True,
    ) -> LoadedModelBundle:
        """Load registered estimator artifact(s) together with metadata into a bundle.

        Args:
            model_name: Canonical registry model name.
            version: Semantic version string.
            verify_checksums: When ``True``, verify SHA-256 integrity before loading.

        Returns:
            ``LoadedModelBundle`` containing the ``ModelVersionRecord`` and a
            component-keyed ``estimators`` dict (empty ``{}`` for algorithmic baselines,
            ``{"sin": ..., "cos": ...}`` for composite wind-direction models).

        Raises:
            ModelNotFoundError: If ``(model_name, version)`` does not exist.
            FileNotFoundError: If any registered artifact file is missing.
            ArtifactIntegrityError: If checksum verification fails or loaded components mismatch.
        """
