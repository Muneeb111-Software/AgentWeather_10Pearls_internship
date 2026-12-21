"""Local JSON-backed filesystem implementation of the AgentWeather Model Registry."""

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import joblib

from agentweather.registry.base import ModelRegistryBackend
from agentweather.registry.schema import (
    ALLOWED_TARGETS,
    ArtifactIntegrityError,
    ArtifactRecord,
    DuplicateVersionError,
    LoadedModelBundle,
    ModelFamily,
    ModelNotFoundError,
    ModelVersionRecord,
    RegistryStatus,
    RegistryValidationError,
    SelectionRole,
    assert_test_metrics_immutable,
    validate_semver,
)

_SAFE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_REGISTRY_DIR = _DEFAULT_PROJECT_ROOT / "models" / "registry"
_INDEX_FILENAME = "registry_index.json"
_ENTRIES_DIRNAME = "entries"
_SCHEMA_VERSION = "1.0"
_CHUNK_SIZE = 65_536


def compute_file_sha256(file_path: Path) -> tuple[str, int]:
    """Compute hex SHA-256 digest and byte size for an existing file."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Artifact file does not exist: {file_path}")
    hasher = sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest(), int(file_path.stat().st_size)


def build_artifact_record(
    artifact_path: Path | str,
    *,
    component: str = "primary",
    project_root: Path | str = _DEFAULT_PROJECT_ROOT,
) -> ArtifactRecord:
    """Create a validated ``ArtifactRecord`` for an artifact inside ``project_root``."""
    root = Path(project_root).resolve()
    raw = Path(artifact_path)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ArtifactIntegrityError(
            f"Artifact path escapes configured project_root: {artifact_path}"
        )
    digest, size_bytes = compute_file_sha256(candidate)
    rel_posix = candidate.relative_to(root).as_posix()
    return ArtifactRecord(
        artifact_path=rel_posix,
        component=component,
        sha256=digest,
        size_bytes=size_bytes,
    )


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Write JSON deterministically to a temporary file and atomically replace target.

    Note on concurrency: ``os.replace`` guarantees readers never observe partially
    written JSON, but does not provide multi-writer distributed locking. Concurrent
    writers racing on registration or index updates are not supported.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.stem}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _read_json_object(json_path: Path, label: str) -> dict[str, Any]:
    """Read a JSON object cleanly, surfacing malformed JSON as ``RegistryValidationError``."""
    try:
        raw_text = json_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RegistryValidationError(f"Failed to read {label} at {json_path}: {exc}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RegistryValidationError(
            f"Malformed JSON in {label} at {json_path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RegistryValidationError(
            f"Expected JSON object in {label} at {json_path}, got {type(data).__name__}."
        )
    return data


def _validate_safe_model_name(model_name: str) -> str:
    """Validate safe deterministic filesystem identifier for ``model_name``."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise RegistryValidationError("'model_name' must be a non-empty string.")
    clean = model_name.strip()
    if clean in {".", ".."} or ".." in clean or not _SAFE_MODEL_NAME_RE.match(clean):
        raise RegistryValidationError(
            f"Unsafe 'model_name' '{model_name}': only [A-Za-z0-9._-] without '..' is allowed."
        )
    return clean


class LocalFilesystemRegistryBackend(ModelRegistryBackend):
    """Local JSON-backed Model Registry storing versioned entries under ``registry_dir``.

    Storage layout:
        - ``<registry_dir>/registry_index.json``: Summary index of registered versions.
        - ``<registry_dir>/entries/<model_name>/v<version>.json``: Full serialized
          ``ModelVersionRecord`` files written atomically via temp file + ``os.replace``.

    Limitations:
        - Designed for single-writer local workflows and Git-tracked JSON metadata.
          While each JSON file update uses atomic ``os.replace`` to avoid partial writes,
          no inter-process lock file is maintained across concurrent writer processes.
        - Artifact paths stored inside ``ArtifactRecord`` must be relative paths that
          resolve strictly inside ``project_root`` (``CWD``-independent).
    """

    def __init__(
        self,
        registry_dir: Path | str | None = None,
        project_root: Path | str | None = None,
    ) -> None:
        self.project_root = (
            Path(project_root).resolve() if project_root is not None else _DEFAULT_PROJECT_ROOT
        )
        self.registry_dir = (
            Path(registry_dir).resolve() if registry_dir is not None else (self.project_root / "models" / "registry").resolve()
        )
        self.entries_dir = self.registry_dir / _ENTRIES_DIRNAME
        self.index_path = self.registry_dir / _INDEX_FILENAME

    def _entry_path(self, model_name: str, version: str) -> Path:
        """Compute deterministic, traversal-safe entry JSON path for ``(model_name, version)``."""
        safe_name = _validate_safe_model_name(model_name)
        validate_semver(version)
        entry_path = (self.entries_dir / safe_name / f"v{version.strip()}.json").resolve()
        if not entry_path.is_relative_to(self.entries_dir.resolve()):
            raise RegistryValidationError(
                f"Registry entry path escapes entries directory for '{model_name}' v{version}."
            )
        return entry_path

    def _resolve_safe_artifact_path(self, artifact_path: str) -> Path:
        """Resolve ``artifact_path`` relative to ``project_root``, blocking path traversal."""
        if not isinstance(artifact_path, str) or not artifact_path.strip() or "\x00" in artifact_path:
            raise ArtifactIntegrityError(f"Invalid artifact_path: {artifact_path!r}")
        raw = Path(artifact_path)
        if raw.is_absolute():
            raise ArtifactIntegrityError(
                f"Artifact path must be relative to project_root, got absolute path: {artifact_path}"
            )
        resolved_root = self.project_root.resolve()
        candidate = (resolved_root / raw).resolve()
        if not candidate.is_relative_to(resolved_root) or candidate == resolved_root:
            raise ArtifactIntegrityError(
                f"Artifact path escapes project_root ({resolved_root}): {artifact_path}"
            )
        return candidate

    def _validate_record_paths(self, record: ModelVersionRecord) -> None:
        """Validate model_name filesystem safety and containment of artifact/metadata paths."""
        _validate_safe_model_name(record.model_name)
        for art in record.artifacts:
            self._resolve_safe_artifact_path(art.artifact_path)
        for meta_path in record.metadata_paths:
            self._resolve_safe_artifact_path(meta_path)

    def _load_index_entries(self) -> list[dict[str, Any]]:
        """Load index entries if ``registry_index.json`` exists; return [] if uninitialized."""
        if not self.index_path.exists():
            return []
        payload = _read_json_object(self.index_path, label="registry index")
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise RegistryValidationError(
                f"Malformed registry index at {self.index_path}: 'entries' must be a list."
            )
        for item in entries:
            if not isinstance(item, dict) or "model_name" not in item or "version" not in item:
                raise RegistryValidationError(
                    f"Malformed entry summary inside registry index at {self.index_path}."
                )
        return list(entries)

    def _write_index_from_records(self, records: list[ModelVersionRecord]) -> None:
        """Atomically persist deterministically sorted index manifest from records."""
        sorted_records = sorted(
            records,
            key=lambda r: (r.target, r.model_name, validate_semver(r.version)),
        )
        index_payload = {
            "schema_version": _SCHEMA_VERSION,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "entries": [
                {
                    "model_name": rec.model_name,
                    "version": rec.version,
                    "target": rec.target,
                    "model_family": rec.model_family.value,
                    "status": rec.status.value,
                    "selection_role": rec.selection_role.value if rec.selection_role else None,
                    "entry_path": self._entry_path(rec.model_name, rec.version)
                    .relative_to(self.registry_dir)
                    .as_posix(),
                }
                for rec in sorted_records
            ],
        }
        _atomic_write_json(self.index_path, index_payload)

    def _load_all_records(self) -> list[ModelVersionRecord]:
        """Load and deserialize all registered records referenced by the registry."""
        index_entries = self._load_index_entries()
        records: list[ModelVersionRecord] = []
        seen_keys: set[tuple[str, str]] = set()

        if index_entries:
            for item in index_entries:
                rec = self.get_version(str(item["model_name"]), str(item["version"]))
                key = (rec.model_name, rec.version)
                if key in seen_keys:
                    raise RegistryValidationError(
                        f"Duplicate index entry detected for '{rec.model_name}' v{rec.version}."
                    )
                seen_keys.add(key)
                records.append(rec)
            return records

        # Fallback if index does not exist yet but entries directory has JSON records
        if self.entries_dir.is_dir():
            for json_file in sorted(self.entries_dir.rglob("*.json")):
                data = _read_json_object(json_file, label="registry entry")
                try:
                    rec = ModelVersionRecord.from_dict(data)
                except (KeyError, TypeError, ValueError) as exc:
                    raise RegistryValidationError(
                        f"Invalid registry record payload in {json_file}: {exc}"
                    ) from exc
                records.append(rec)
        return records

    def register_version(self, record: ModelVersionRecord) -> ModelVersionRecord:
        """Persist a new ``ModelVersionRecord`` atomically, rejecting duplicates."""
        if not isinstance(record, ModelVersionRecord):
            raise RegistryValidationError(
                f"Expected ModelVersionRecord instance, got {type(record).__name__}."
            )
        self._validate_record_paths(record)

        entry_path = self._entry_path(record.model_name, record.version)
        existing_records = self._load_all_records()
        key = (record.model_name, record.version)
        if entry_path.exists() or any((r.model_name, r.version) == key for r in existing_records):
            raise DuplicateVersionError(
                f"Model version already exists in registry: '{record.model_name}' v{record.version}."
            )

        _atomic_write_json(entry_path, record.to_dict())
        self._write_index_from_records([*existing_records, record])
        return record

    def get_version(self, model_name: str, version: str) -> ModelVersionRecord:
        """Retrieve an exact ``(model_name, version)`` record from its entry JSON."""
        entry_path = self._entry_path(model_name, version)
        if not entry_path.is_file():
            raise ModelNotFoundError(
                f"Model version not found in registry: '{model_name}' v{version}."
            )
        data = _read_json_object(entry_path, label=f"registry entry '{model_name}' v{version}")
        try:
            record = ModelVersionRecord.from_dict(data)
        except (KeyError, TypeError, ValueError) as exc:
            raise RegistryValidationError(
                f"Invalid registry entry schema at {entry_path}: {exc}"
            ) from exc

        if (record.model_name, record.version) != (model_name.strip(), version.strip()):
            raise RegistryValidationError(
                f"Entry file mismatch at {entry_path}: found '{record.model_name}' v{record.version}."
            )
        return record

    def list_versions(
        self,
        target: str | None = None,
        model_name: str | None = None,
        model_family: ModelFamily | str | None = None,
        status: RegistryStatus | str | None = None,
        selection_role: SelectionRole | str | None = None,
    ) -> list[ModelVersionRecord]:
        """List registered versions matching filter criteria, deterministically ordered."""
        if target is not None and target not in ALLOWED_TARGETS:
            raise RegistryValidationError(f"Unsupported target filter '{target}'.")

        fam_filter: ModelFamily | None = None
        if model_family is not None:
            try:
                fam_filter = ModelFamily(model_family)
            except ValueError as exc:
                raise RegistryValidationError(f"Invalid model_family filter '{model_family}'.") from exc

        status_filter: RegistryStatus | None = None
        if status is not None:
            try:
                status_filter = RegistryStatus(status)
            except ValueError as exc:
                raise RegistryValidationError(f"Invalid status filter '{status}'.") from exc

        role_filter: SelectionRole | None = None
        if selection_role is not None:
            try:
                role_filter = SelectionRole(selection_role)
            except ValueError as exc:
                raise RegistryValidationError(
                    f"Invalid selection_role filter '{selection_role}'."
                ) from exc

        records = self._load_all_records()
        if target is not None:
            records = [r for r in records if r.target == target]
        if model_name is not None:
            records = [r for r in records if r.model_name == model_name]
        if fam_filter is not None:
            records = [r for r in records if r.model_family == fam_filter]
        if status_filter is not None:
            records = [r for r in records if r.status == status_filter]
        if role_filter is not None:
            records = [r for r in records if r.selection_role == role_filter]

        return sorted(records, key=lambda r: (r.target, r.model_name, validate_semver(r.version)))

    def get_active_for_target(
        self,
        target: str,
        *,
        include_co_candidates: bool = True,
    ) -> list[ModelVersionRecord]:
        """Return approved entries for ``target`` without collapsing co-candidates."""
        if target not in ALLOWED_TARGETS:
            raise RegistryValidationError(f"Unsupported forecast target '{target}'.")
        approved = self.list_versions(target=target, status=RegistryStatus.APPROVED)
        if not include_co_candidates:
            approved = [r for r in approved if r.selection_role != SelectionRole.CO_CANDIDATE]
        return approved

    def _update_status(
        self,
        model_name: str,
        version: str,
        new_status: RegistryStatus,
        *,
        reason: str | None = None,
    ) -> ModelVersionRecord:
        """Persist explicit status transition without altering peer versions."""
        existing = self.get_version(model_name, version)
        updated = existing.with_status(new_status, reason=reason)
        assert_test_metrics_immutable(existing, updated)

        all_records = self._load_all_records()
        replaced_records = [
            updated if (r.model_name, r.version) == (updated.model_name, updated.version) else r
            for r in all_records
        ]
        _atomic_write_json(self._entry_path(updated.model_name, updated.version), updated.to_dict())
        self._write_index_from_records(replaced_records)
        return updated

    def promote_version(
        self,
        model_name: str,
        version: str,
        *,
        reason: str | None = None,
    ) -> ModelVersionRecord:
        """Explicitly promote one version to ``APPROVED`` without archiving siblings."""
        return self._update_status(model_name, version, RegistryStatus.APPROVED, reason=reason)

    def archive_version(
        self,
        model_name: str,
        version: str,
        *,
        reason: str | None = None,
    ) -> ModelVersionRecord:
        """Explicitly archive one version while preserving immutable test metrics."""
        return self._update_status(model_name, version, RegistryStatus.ARCHIVED, reason=reason)

    def verify_artifacts(self, model_name: str, version: str) -> bool:
        """Verify existence, file sizes, and SHA-256 checksums for ``(model_name, version)``."""
        record = self.get_version(model_name, version)
        if not record.artifacts:
            return True

        for art in record.artifacts:
            resolved = self._resolve_safe_artifact_path(art.artifact_path)
            actual_sha, actual_size = compute_file_sha256(resolved)
            if actual_size != art.size_bytes:
                raise ArtifactIntegrityError(
                    f"Size mismatch for '{model_name}' v{version} component '{art.component}': "
                    f"expected {art.size_bytes} bytes, got {actual_size} bytes ({resolved})."
                )
            if actual_sha != art.sha256:
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch for '{model_name}' v{version} component '{art.component}': "
                    f"expected {art.sha256}, got {actual_sha} ({resolved})."
                )
        return True

    def load_model_bundle(
        self,
        model_name: str,
        version: str,
        *,
        verify_checksums: bool = True,
    ) -> LoadedModelBundle:
        """Load registered joblib artifact(s) safely after optional integrity verification."""
        record = self.get_version(model_name, version)
        if verify_checksums:
            self.verify_artifacts(model_name, version)

        estimators: dict[str, Any] = {}
        for art in record.artifacts:
            resolved = self._resolve_safe_artifact_path(art.artifact_path)
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Artifact file missing for '{model_name}' v{version} component '{art.component}': {resolved}"
                )
            estimators[art.component] = joblib.load(resolved)

        return LoadedModelBundle(record=record, estimators=estimators)
