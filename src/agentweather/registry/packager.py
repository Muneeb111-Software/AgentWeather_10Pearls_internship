"""Deterministic artifact bundle packaging and manifest verification for Phase 5 Step 5B."""

import argparse
import gzip
import json
import os
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentweather.models.config import PROJECT_ROOT
from agentweather.registry.base import ModelRegistryBackend
from agentweather.registry.local_backend import (
    LocalFilesystemRegistryBackend,
    _atomic_write_json,
    compute_file_sha256,
)
from agentweather.registry.schema import ArtifactIntegrityError, RegistryValidationError

DEFAULT_BUNDLE_VERSION = "1.0.0"
MANIFEST_SCHEMA_VERSION = "1.0"
EXPECTED_PHASE4_ARTIFACT_COUNT = 22
_ARCHIVE_READ_CHUNK = 65_536


@dataclass(frozen=True)
class BundleArtifactEntry:
    """Single deterministic entry recorded inside the release artifact manifest."""

    artifact_path: str
    size_bytes: int
    sha256: str
    model_name: str
    version: str
    target: str
    model_family: str
    component: str
    selection_role: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize bundle artifact entry to JSON-compatible dict."""
        return {
            "artifact_path": self.artifact_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "model_name": self.model_name,
            "version": self.version,
            "target": self.target,
            "model_family": self.model_family,
            "component": self.component,
            "selection_role": self.selection_role,
        }


@dataclass(frozen=True)
class PackageResult:
    """Summary returned after deterministic packaging and verification."""

    bundle_version: str
    archive_path: Path
    manifest_path: Path
    archive_name: str
    archive_sha256: str
    archive_size_bytes: int
    total_artifacts: int
    total_uncompressed_bytes: int
    verified_extracted_count: int


def default_archive_filename(bundle_version: str = DEFAULT_BUNDLE_VERSION) -> str:
    """Return canonical versioned tarball filename for a Phase 4 artifact bundle."""
    return f"phase4-artifacts-v{bundle_version}.tar.gz"


def collect_bundle_entries(
    backend: ModelRegistryBackend,
    *,
    project_root: Path = PROJECT_ROOT,
) -> list[BundleArtifactEntry]:
    """Collect deterministically sorted artifact entries verified against registry metadata."""
    resolved_root = Path(project_root).resolve()
    records = backend.list_versions()
    by_path: dict[str, BundleArtifactEntry] = {}

    for rec in records:
        backend.verify_artifacts(rec.model_name, rec.version)
        for art in rec.artifacts:
            rel_posix = Path(art.artifact_path).as_posix()
            if rel_posix in by_path:
                raise RegistryValidationError(
                    f"Duplicate artifact path referenced in registry: {rel_posix}"
                )
            full_path = (resolved_root / rel_posix).resolve()
            if not full_path.is_relative_to(resolved_root) or not full_path.is_file():
                raise FileNotFoundError(f"Missing registered artifact on disk: {full_path}")

            actual_sha, actual_size = compute_file_sha256(full_path)
            if actual_size != art.size_bytes or actual_sha != art.sha256:
                raise ArtifactIntegrityError(
                    f"Artifact '{rel_posix}' does not match registry checksum/size."
                )

            by_path[rel_posix] = BundleArtifactEntry(
                artifact_path=rel_posix,
                size_bytes=actual_size,
                sha256=actual_sha,
                model_name=rec.model_name,
                version=rec.version,
                target=rec.target,
                model_family=rec.model_family.value,
                component=art.component,
                selection_role=rec.selection_role.value if rec.selection_role else None,
            )

    return [by_path[k] for k in sorted(by_path.keys())]


def _write_deterministic_tar_gz(
    entries: list[BundleArtifactEntry],
    archive_path: Path,
    *,
    project_root: Path,
) -> tuple[str, int]:
    """Create a byte-deterministic ``.tar.gz`` archive atomically without OS/mtime variance."""
    resolved_root = Path(project_root).resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(archive_path.parent),
        prefix=f".{archive_path.stem}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as raw_out:
            with gzip.GzipFile(fileobj=raw_out, mode="wb", compresslevel=9, mtime=0) as gz_out:
                with tarfile.open(fileobj=gz_out, mode="w") as tar:
                    for entry in entries:
                        src_file = (resolved_root / entry.artifact_path).resolve()
                        if not src_file.is_file():
                            raise FileNotFoundError(f"Missing source artifact: {src_file}")

                        info = tarfile.TarInfo(name=entry.artifact_path)
                        info.size = entry.size_bytes
                        info.mtime = 0
                        info.mode = 0o644
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.type = tarfile.REGTYPE

                        with src_file.open("rb") as src_handle:
                            tar.addfile(info, fileobj=src_handle)
            raw_out.flush()
            os.fsync(raw_out.fileno())
        os.replace(tmp_path, archive_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return compute_file_sha256(archive_path)


def verify_artifact_archive(
    archive_path: Path,
    manifest_payload: dict[str, Any] | Path,
) -> int:
    """Verify archive checksum, exact member list, and temp-extracted file checksums/sizes."""
    if isinstance(manifest_payload, Path):
        manifest = json.loads(manifest_payload.read_text(encoding="utf-8"))
    else:
        manifest = manifest_payload

    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive file does not exist: {archive_path}")

    actual_arch_sha, actual_arch_size = compute_file_sha256(archive_path)
    if actual_arch_size != manifest["archive_size_bytes"] or actual_arch_sha != manifest["archive_sha256"]:
        raise ArtifactIntegrityError(
            f"Archive checksum/size mismatch for {archive_path}: expected "
            f"{manifest['archive_sha256']} ({manifest['archive_size_bytes']} B), "
            f"got {actual_arch_sha} ({actual_arch_size} B)."
        )

    expected_by_path: dict[str, dict[str, Any]] = {
        item["artifact_path"]: item for item in manifest["artifacts"]
    }
    expected_paths = set(expected_by_path.keys())
    if len(expected_paths) != manifest["total_artifacts"]:
        raise RegistryValidationError("Manifest total_artifacts does not match unique entries.")

    with tarfile.open(archive_path, mode="r:gz") as tar:
        members = tar.getmembers()
        actual_names: list[str] = []
        for member in members:
            if not member.isreg():
                raise ArtifactIntegrityError(
                    f"Unexpected non-regular tar member '{member.name}' in archive."
                )
            p = Path(member.name)
            if member.name.startswith(("/", "\\")) or p.is_absolute() or ".." in p.parts:
                raise ArtifactIntegrityError(
                    f"Unsafe tar member path '{member.name}' in archive."
                )
            actual_names.append(p.as_posix())

        if len(actual_names) != len(set(actual_names)):
            raise ArtifactIntegrityError("Duplicate member paths detected inside archive.")
        if set(actual_names) != expected_paths:
            unexpected = sorted(set(actual_names) - expected_paths)
            missing = sorted(expected_paths - set(actual_names))
            raise ArtifactIntegrityError(
                f"Archive member mismatch: unexpected={unexpected}, missing={missing}."
            )

        with tempfile.TemporaryDirectory() as extract_tmp:
            extract_root = Path(extract_tmp)
            tar.extractall(path=extract_root, filter="data")

            verified_count = 0
            for rel_path, spec in sorted(expected_by_path.items()):
                extracted_file = (extract_root / rel_path).resolve()
                if not extracted_file.is_relative_to(extract_root.resolve()) or not extracted_file.is_file():
                    raise FileNotFoundError(
                        f"Expected extracted artifact missing at temp path: {rel_path}"
                    )
                ext_sha, ext_size = compute_file_sha256(extracted_file)
                if ext_size != spec["size_bytes"] or ext_sha != spec["sha256"]:
                    raise ArtifactIntegrityError(
                        f"Extracted artifact mismatch for '{rel_path}': expected "
                        f"{spec['sha256']} ({spec['size_bytes']} B), got {ext_sha} ({ext_size} B)."
                    )
                verified_count += 1

    return verified_count


def package_frozen_artifacts(
    backend: ModelRegistryBackend | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
    bundle_version: str = DEFAULT_BUNDLE_VERSION,
    archive_dir: Path | None = None,
    manifest_path: Path | None = None,
    expected_artifact_count: int | None = EXPECTED_PHASE4_ARTIFACT_COUNT,
) -> PackageResult:
    """Package registered serialized artifacts into a deterministic archive and manifest."""
    resolved_root = Path(project_root).resolve()
    registry = (
        backend
        if backend is not None
        else LocalFilesystemRegistryBackend(project_root=resolved_root)
    )

    entries = collect_bundle_entries(registry, project_root=resolved_root)
    if expected_artifact_count is not None and len(entries) != expected_artifact_count:
        raise RegistryValidationError(
            f"Expected {expected_artifact_count} unique artifacts, found {len(entries)}."
        )

    archive_name = default_archive_filename(bundle_version)
    target_archive_dir = (
        Path(archive_dir).resolve() if archive_dir is not None else (resolved_root / "dist").resolve()
    )
    archive_path = target_archive_dir / archive_name

    target_manifest_path = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else (resolved_root / "models" / "registry" / "artifact_manifest.json").resolve()
    )

    archive_sha256, archive_size_bytes = _write_deterministic_tar_gz(
        entries,
        archive_path,
        project_root=resolved_root,
    )

    total_uncompressed = sum(e.size_bytes for e in entries)
    try:
        archive_rel_posix = archive_path.relative_to(resolved_root).as_posix()
    except ValueError:
        archive_rel_posix = archive_name

    manifest_payload: dict[str, Any] = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "bundle_version": bundle_version,
        "archive_name": archive_name,
        "archive_rel_path": archive_rel_posix,
        "archive_size_bytes": archive_size_bytes,
        "archive_sha256": archive_sha256,
        "total_artifacts": len(entries),
        "total_uncompressed_bytes": total_uncompressed,
        "github_release_attachment": {
            "recommended_tag": f"phase4-artifacts-v{bundle_version}",
            "asset_filename": archive_name,
            "extract_target": "repository_root",
            "expected_restored_prefix": "models/phase4/",
            "verification_step": "Verify archive_sha256 and each entry sha256 via verify_artifact_archive / LocalFilesystemRegistryBackend.verify_artifacts",
        },
        "artifacts": [e.to_dict() for e in entries],
    }
    _atomic_write_json(target_manifest_path, manifest_payload)

    verified_count = verify_artifact_archive(archive_path, target_manifest_path)
    return PackageResult(
        bundle_version=bundle_version,
        archive_path=archive_path,
        manifest_path=target_manifest_path,
        archive_name=archive_name,
        archive_sha256=archive_sha256,
        archive_size_bytes=archive_size_bytes,
        total_artifacts=len(entries),
        total_uncompressed_bytes=total_uncompressed,
        verified_extracted_count=verified_count,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for frozen artifact packaging."""
    parser = argparse.ArgumentParser(
        description="Package Phase 4 model artifacts deterministically and verify extraction."
    )
    parser.add_argument(
        "--bundle-version",
        default=DEFAULT_BUNDLE_VERSION,
        help=f"Semantic bundle version tag (default: {DEFAULT_BUNDLE_VERSION}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Create the Phase 4 artifact bundle, generate manifest, and verify extracted contents."""
    args = parse_args(argv)
    try:
        result = package_frozen_artifacts(
            project_root=PROJECT_ROOT,
            bundle_version=args.bundle_version,
        )
    except Exception as exc:
        print(f"Artifact packaging failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 5 Step 5B frozen artifact packaging completed and verified.")
    print(f"Bundle version:        {result.bundle_version}")
    print(f"Archive path:          {result.archive_path}")
    print(f"Archive size (bytes):  {result.archive_size_bytes}")
    print(f"Archive SHA-256:       {result.archive_sha256}")
    print(f"Manifest path:         {result.manifest_path}")
    print(f"Total artifacts:       {result.total_artifacts} (extracted & verified: {result.verified_extracted_count})")
    print(f"Total uncompressed B:  {result.total_uncompressed_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
