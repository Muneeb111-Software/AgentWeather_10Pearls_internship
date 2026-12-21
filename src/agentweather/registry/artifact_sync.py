"""Offline/remote artifact hydration and integrity verification for AgentWeather.

Restores Git-ignored ``.joblib`` model artifacts into their expected ``models/phase4/...``
paths on a fresh clone using ``models/registry/artifact_manifest.json`` and either a local
archive path or an external archive URL (for example, a GitHub Release asset URL passed
via ``--archive-url`` or ``AGENTWEATHER_ARTIFACTS_URL``).

GitHub Release URL usage (no release is downloaded automatically without user invocation):
    Recommended asset URL pattern once published on tag ``phase4-artifacts-v1.0.0``:
    ``https://github.com/Muneeb111-Software/AgentWeather_10Pearls_internship/releases/download/phase4-artifacts-v1.0.0/phase4-artifacts-v1.0.0.tar.gz``

    Fresh-clone hydration command example:
    ``python -m agentweather.registry.artifact_sync --archive-url <RELEASE_ASSET_URL>``
"""

import argparse
from dataclasses import dataclass
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from agentweather.models.config import PROJECT_ROOT
from agentweather.registry.local_backend import compute_file_sha256
from agentweather.registry.packager import verify_artifact_archive
from agentweather.registry.schema import ArtifactIntegrityError, RegistryValidationError

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MANIFEST_REL_PATH = Path("models") / "registry" / "artifact_manifest.json"
ARTIFACT_URL_ENV_VAR = "AGENTWEATHER_ARTIFACTS_URL"
_DOWNLOAD_CHUNK_BYTES = 65_536
_DEFAULT_DOWNLOAD_TIMEOUT_SEC = 60


@dataclass(frozen=True)
class HydrationStatus:
    """Read-only inspection of current local artifact hydration state against manifest."""

    bundle_version: str
    archive_name: str
    total_expected: int
    hydrated_paths: tuple[str, ...]
    missing_paths: tuple[str, ...]
    mismatched_paths: tuple[str, ...]

    @property
    def is_fully_hydrated(self) -> bool:
        """Return True only when every expected artifact exists locally with matching SHA-256."""
        return (
            len(self.hydrated_paths) == self.total_expected
            and not self.missing_paths
            and not self.mismatched_paths
        )

    @property
    def has_conflicts(self) -> bool:
        """Return True if any existing local artifact differs in size or SHA-256."""
        return len(self.mismatched_paths) > 0


@dataclass(frozen=True)
class HydrationResult:
    """Summary returned after a hydration check or artifact restoration run."""

    bundle_version: str
    archive_name: str
    archive_sha256: str
    source_kind: str
    dry_run: bool
    total_expected: int
    already_hydrated_count: int
    restored_count: int
    verified_total_count: int
    restored_paths: tuple[str, ...]


def _validate_safe_relative_artifact_path(rel_path: Any, *, project_root: Path) -> Path:
    """Validate that a manifest artifact path is safe relative POSIX inside ``project_root``."""
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
        raise RegistryValidationError(f"Invalid manifest artifact_path: {rel_path!r}")
    if "\\" in rel_path or rel_path.startswith("/") or ":" in rel_path:
        raise ArtifactIntegrityError(
            f"Manifest artifact_path must be clean relative POSIX without drive/backslash: {rel_path!r}"
        )
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        raise ArtifactIntegrityError(f"Unsafe manifest artifact_path traversal: {rel_path!r}")
    resolved_root = project_root.resolve()
    candidate = (resolved_root / p).resolve()
    if not candidate.is_relative_to(resolved_root) or candidate == resolved_root:
        raise ArtifactIntegrityError(
            f"Manifest artifact_path escapes project_root ({resolved_root}): {rel_path!r}"
        )
    return candidate


def validate_manifest(
    manifest_payload: dict[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Validate structure, checksum formats, counts, and paths of ``artifact_manifest.json``."""
    if not isinstance(manifest_payload, dict):
        raise RegistryValidationError("Manifest payload must be a JSON object.")

    required_top = (
        "manifest_schema_version",
        "bundle_version",
        "archive_name",
        "archive_size_bytes",
        "archive_sha256",
        "total_artifacts",
        "total_uncompressed_bytes",
        "artifacts",
    )
    missing = [k for k in required_top if k not in manifest_payload]
    if missing:
        raise RegistryValidationError(
            f"Manifest missing required field(s): {', '.join(missing)}"
        )

    for str_key in ("manifest_schema_version", "bundle_version", "archive_name"):
        val = manifest_payload[str_key]
        if not isinstance(val, str) or not val.strip():
            raise RegistryValidationError(f"Manifest field '{str_key}' must be a non-empty string.")

    arch_sha = str(manifest_payload["archive_sha256"]).lower()
    if not _SHA256_RE.match(arch_sha):
        raise RegistryValidationError("Manifest 'archive_sha256' must be a 64-character hex digest.")

    for int_key in ("archive_size_bytes", "total_artifacts", "total_uncompressed_bytes"):
        ival = manifest_payload[int_key]
        if isinstance(ival, bool) or not isinstance(ival, int) or ival <= 0:
            raise RegistryValidationError(f"Manifest field '{int_key}' must be a positive integer.")

    artifacts = manifest_payload["artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise RegistryValidationError("Manifest 'artifacts' must be a non-empty list.")

    seen_paths: set[str] = set()
    sum_bytes = 0
    for idx, item in enumerate(artifacts):
        if not isinstance(item, dict):
            raise RegistryValidationError(f"Manifest artifacts[{idx}] must be a JSON object.")
        for req_k in ("artifact_path", "size_bytes", "sha256"):
            if req_k not in item:
                raise RegistryValidationError(
                    f"Manifest artifacts[{idx}] missing required field '{req_k}'."
                )

        _validate_safe_relative_artifact_path(item["artifact_path"], project_root=project_root)
        norm_path = Path(item["artifact_path"]).as_posix()
        if norm_path != item["artifact_path"]:
            raise RegistryValidationError(
                f"Manifest artifacts[{idx}].artifact_path must use normalized POSIX form: {item['artifact_path']!r}"
            )
        if norm_path in seen_paths:
            raise RegistryValidationError(f"Duplicate artifact_path in manifest: {norm_path}")
        seen_paths.add(norm_path)

        sz = item["size_bytes"]
        if isinstance(sz, bool) or not isinstance(sz, int) or sz < 0:
            raise RegistryValidationError(
                f"Manifest artifacts[{idx}].size_bytes must be a non-negative integer."
            )
        sum_bytes += sz

        item_sha = str(item["sha256"]).lower()
        if not _SHA256_RE.match(item_sha):
            raise RegistryValidationError(
                f"Manifest artifacts[{idx}].sha256 must be a 64-character hex digest."
            )

    if len(artifacts) != manifest_payload["total_artifacts"]:
        raise RegistryValidationError(
            f"Manifest total_artifacts ({manifest_payload['total_artifacts']}) does not match "
            f"len(artifacts) ({len(artifacts)})."
        )
    if sum_bytes != manifest_payload["total_uncompressed_bytes"]:
        raise RegistryValidationError(
            f"Manifest total_uncompressed_bytes ({manifest_payload['total_uncompressed_bytes']}) "
            f"does not match sum(size_bytes) ({sum_bytes})."
        )

    return manifest_payload


def load_and_validate_manifest(
    manifest_path: Path | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load ``artifact_manifest.json`` cleanly and validate its schema and paths."""
    resolved_root = Path(project_root).resolve()
    target_manifest = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else (resolved_root / DEFAULT_MANIFEST_REL_PATH).resolve()
    )
    if not target_manifest.is_file():
        raise FileNotFoundError(f"Artifact manifest file not found: {target_manifest}")

    try:
        payload = json.loads(target_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryValidationError(
            f"Malformed JSON in artifact manifest at {target_manifest}: {exc}"
        ) from exc

    return validate_manifest(payload, project_root=resolved_root)


def check_hydration_status(
    manifest: dict[str, Any] | Path | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
) -> HydrationStatus:
    """Inspect local filesystem artifacts against manifest without modifying any files."""
    resolved_root = Path(project_root).resolve()
    if isinstance(manifest, dict):
        validated = validate_manifest(manifest, project_root=resolved_root)
    else:
        validated = load_and_validate_manifest(manifest, project_root=resolved_root)

    hydrated: list[str] = []
    missing: list[str] = []
    mismatched: list[str] = []

    for item in validated["artifacts"]:
        rel_path = item["artifact_path"]
        dest_file = _validate_safe_relative_artifact_path(rel_path, project_root=resolved_root)
        if not dest_file.exists():
            missing.append(rel_path)
            continue
        if not dest_file.is_file():
            mismatched.append(rel_path)
            continue

        actual_sha, actual_size = compute_file_sha256(dest_file)
        if actual_size == item["size_bytes"] and actual_sha == str(item["sha256"]).lower():
            hydrated.append(rel_path)
        else:
            mismatched.append(rel_path)

    return HydrationStatus(
        bundle_version=validated["bundle_version"],
        archive_name=validated["archive_name"],
        total_expected=validated["total_artifacts"],
        hydrated_paths=tuple(hydrated),
        missing_paths=tuple(missing),
        mismatched_paths=tuple(mismatched),
    )


def download_archive(
    url: str,
    destination_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
    timeout: int = _DEFAULT_DOWNLOAD_TIMEOUT_SEC,
) -> tuple[Path, str, int]:
    """Stream-download an archive to a temp file, verify SHA-256, and place atomically."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Download URL must be a non-empty string.")
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in {"https", "http"} or not parsed.netloc:
        raise ValueError(
            f"Unsupported download URL scheme or host: {url!r}. Only http(s) URLs are supported; "
            "pass local files via archive_path."
        )

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(destination_path.parent),
        prefix=f".{destination_path.stem}_",
        suffix=".download.tmp",
    )
    tmp_path = Path(tmp_name)

    try:
        with os.fdopen(fd, "wb") as out_handle:
            with requests.get(url.strip(), stream=True, timeout=timeout) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                    if chunk:
                        out_handle.write(chunk)
            out_handle.flush()
            os.fsync(out_handle.fileno())

        actual_sha, actual_size = compute_file_sha256(tmp_path)
        if expected_size_bytes is not None and actual_size != expected_size_bytes:
            raise ArtifactIntegrityError(
                f"Downloaded archive size mismatch from {url}: expected {expected_size_bytes} B, "
                f"got {actual_size} B."
            )
        if expected_sha256 is not None and actual_sha != expected_sha256.lower():
            raise ArtifactIntegrityError(
                f"Downloaded archive SHA-256 mismatch from {url}: expected {expected_sha256}, "
                f"got {actual_sha}."
            )

        os.replace(tmp_path, destination_path)
        return destination_path, actual_sha, actual_size
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy_file(src_file: Path, dest_file: Path) -> None:
    """Copy a verified file via a sibling temporary file and atomic ``os.replace``."""
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_file.parent),
        prefix=f".{dest_file.stem}_",
        suffix=".hydrate.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst_handle, src_file.open("rb") as src_handle:
            shutil.copyfileobj(src_handle, dst_handle, length=_DOWNLOAD_CHUNK_BYTES)
            dst_handle.flush()
            os.fsync(dst_handle.fileno())
        os.replace(tmp_path, dest_file)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _rollback_newly_written(created_files: list[Path]) -> None:
    """Remove any artifacts written during an aborted hydration attempt."""
    for path in created_files:
        if path.exists():
            path.unlink(missing_ok=True)


def hydrate_artifacts(
    *,
    manifest_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    archive_path: Path | None = None,
    archive_url: str | None = None,
    dry_run: bool = False,
    timeout: int = _DEFAULT_DOWNLOAD_TIMEOUT_SEC,
) -> HydrationResult:
    """Safely hydrate and verify Git-ignored model artifacts from a bundle or URL.

    Existing files on disk are never overwritten silently:
    - Matching size and SHA-256 -> treated as already hydrated.
    - Mismatched size or SHA-256 -> raises ``ArtifactIntegrityError``.
    """
    resolved_root = Path(project_root).resolve()
    manifest = load_and_validate_manifest(manifest_path, project_root=resolved_root)

    status = check_hydration_status(manifest, project_root=resolved_root)
    if status.has_conflicts:
        raise ArtifactIntegrityError(
            "Existing local artifact(s) differ from manifest checksum/size; refusing to "
            f"silently overwrite: {', '.join(status.mismatched_paths)}"
        )

    if status.is_fully_hydrated:
        return HydrationResult(
            bundle_version=manifest["bundle_version"],
            archive_name=manifest["archive_name"],
            archive_sha256=manifest["archive_sha256"],
            source_kind="already_hydrated",
            dry_run=dry_run,
            total_expected=manifest["total_artifacts"],
            already_hydrated_count=len(status.hydrated_paths),
            restored_count=0,
            verified_total_count=len(status.hydrated_paths),
            restored_paths=(),
        )

    if dry_run:
        if archive_path is not None:
            resolved_arch = Path(archive_path).resolve()
            if not resolved_arch.is_file():
                raise FileNotFoundError(f"Offline archive file not found: {resolved_arch}")
            verify_artifact_archive(resolved_arch, manifest)
            src_kind = "local_archive_dry_run"
        elif archive_url is not None:
            src_kind = "remote_url_dry_run"
        else:
            src_kind = "local_status_dry_run"

        return HydrationResult(
            bundle_version=manifest["bundle_version"],
            archive_name=manifest["archive_name"],
            archive_sha256=manifest["archive_sha256"],
            source_kind=src_kind,
            dry_run=True,
            total_expected=manifest["total_artifacts"],
            already_hydrated_count=len(status.hydrated_paths),
            restored_count=0,
            verified_total_count=len(status.hydrated_paths),
            restored_paths=(),
        )

    if archive_path is not None and archive_url is not None:
        raise ValueError("Specify either archive_path or archive_url, not both.")
    if archive_path is None and archive_url is None:
        raise ValueError(
            f"Missing artifacts ({len(status.missing_paths)}) require either an offline --archive-path "
            f"or a remote --archive-url (or {ARTIFACT_URL_ENV_VAR})."
        )

    with tempfile.TemporaryDirectory() as workspace_tmp:
        workspace_dir = Path(workspace_tmp)

        if archive_path is not None:
            staged_archive = Path(archive_path).resolve()
            if not staged_archive.is_file():
                raise FileNotFoundError(f"Offline archive file not found: {staged_archive}")
            source_kind = "local_archive"
        else:
            assert archive_url is not None
            staged_archive = workspace_dir / manifest["archive_name"]
            download_archive(
                archive_url,
                staged_archive,
                expected_sha256=manifest["archive_sha256"],
                expected_size_bytes=manifest["archive_size_bytes"],
                timeout=timeout,
            )
            source_kind = "remote_url"

        # Reuse packager verification (checks archive SHA-256/size, safe regular members,
        # no symlinks/hardlinks/traversal/unexpected/duplicates, and temp extracted hashes).
        verify_artifact_archive(staged_archive, manifest)

        staging_extract_dir = workspace_dir / "extracted"
        staging_extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(staged_archive, mode="r:gz") as tar:
            tar.extractall(path=staging_extract_dir, filter="data")

        # Stage-verify every missing artifact before moving any file into destination.
        staged_pairs: list[tuple[str, Path, Path]] = []
        missing_set = set(status.missing_paths)
        for item in manifest["artifacts"]:
            rel_path = item["artifact_path"]
            if rel_path not in missing_set:
                continue

            dest_file = _validate_safe_relative_artifact_path(rel_path, project_root=resolved_root)
            if dest_file.exists():
                raise ArtifactIntegrityError(
                    f"Destination artifact appeared unexpectedly during hydration: {dest_file}"
                )

            staged_file = (staging_extract_dir / rel_path).resolve()
            if not staged_file.is_relative_to(staging_extract_dir.resolve()) or not staged_file.is_file():
                raise FileNotFoundError(f"Missing staged extracted file: {rel_path}")
            staged_sha, staged_size = compute_file_sha256(staged_file)
            if staged_size != item["size_bytes"] or staged_sha != str(item["sha256"]).lower():
                raise ArtifactIntegrityError(
                    f"Staged artifact checksum/size mismatch for '{rel_path}'."
                )
            staged_pairs.append((rel_path, staged_file, dest_file))

        written_files: list[Path] = []
        restored_paths: list[str] = []
        try:
            for rel_path, staged_file, dest_file in staged_pairs:
                _atomic_copy_file(staged_file, dest_file)
                written_files.append(dest_file)
                restored_paths.append(rel_path)

            final_status = check_hydration_status(manifest, project_root=resolved_root)
            if not final_status.is_fully_hydrated:
                raise ArtifactIntegrityError(
                    f"Post-hydration verification failed: missing={final_status.missing_paths}, "
                    f"mismatched={final_status.mismatched_paths}"
                )
        except Exception:
            _rollback_newly_written(written_files)
            raise

    return HydrationResult(
        bundle_version=manifest["bundle_version"],
        archive_name=manifest["archive_name"],
        archive_sha256=manifest["archive_sha256"],
        source_kind=source_kind,
        dry_run=False,
        total_expected=manifest["total_artifacts"],
        already_hydrated_count=len(status.hydrated_paths),
        restored_count=len(restored_paths),
        verified_total_count=manifest["total_artifacts"],
        restored_paths=tuple(restored_paths),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for artifact hydration and verification."""
    parser = argparse.ArgumentParser(
        description=(
            "Hydrate and verify frozen AgentWeather model artifacts from a local archive or "
            "GitHub Release asset URL using artifact_manifest.json."
        )
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Path to artifact_manifest.json (defaults to models/registry/artifact_manifest.json).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Target repository root where models/phase4/... artifacts are restored.",
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        default=None,
        help="Optional local .tar.gz bundle path for offline hydration or verification.",
    )
    parser.add_argument(
        "--archive-url",
        default=None,
        help=(
            "Optional remote HTTP(S) asset URL (for example a GitHub Release asset URL). "
            f"Falls back to {ARTIFACT_URL_ENV_VAR} if set."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect hydration status (and verify --archive-path if supplied) without writing files.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=_DEFAULT_DOWNLOAD_TIMEOUT_SEC,
        help=f"HTTP download timeout in seconds (default: {_DEFAULT_DOWNLOAD_TIMEOUT_SEC}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for checking or hydrating frozen AgentWeather model artifacts."""
    args = parse_args(argv)
    url = args.archive_url or (None if args.archive_path else os.environ.get(ARTIFACT_URL_ENV_VAR))
    try:
        result = hydrate_artifacts(
            manifest_path=args.manifest_path,
            project_root=args.project_root,
            archive_path=args.archive_path,
            archive_url=url,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"Artifact hydration failed: {exc}", file=sys.stderr)
        return 1

    print("AgentWeather artifact hydration status:")
    print(f"  Bundle version:   {result.bundle_version}")
    print(f"  Archive name:     {result.archive_name}")
    print(f"  Source mode:      {result.source_kind} (dry_run={result.dry_run})")
    print(f"  Already hydrated: {result.already_hydrated_count}/{result.total_expected}")
    print(f"  Restored now:     {result.restored_count}")
    print(f"  Verified total:   {result.verified_total_count}/{result.total_expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
