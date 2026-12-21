"""Synthetic unit tests for Phase 5 Step 5B deterministic artifact packaging."""

import json
import sys
import tarfile
import tempfile
import time
import unittest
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
    LocalFilesystemRegistryBackend,
    ModelFamily,
    ModelVersionRecord,
    SelectionRole,
    build_artifact_record,
    compute_file_sha256,
    package_frozen_artifacts,
    verify_artifact_archive,
)


def _write_dummy_joblib(path: Path, slope: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.array([[0.0], [1.0], [2.0]])
    y = slope * x.ravel() + 0.5
    joblib.dump(Ridge(alpha=1.0).fit(x, y), path)


def _setup_synthetic_registry(root: Path) -> LocalFilesystemRegistryBackend:
    backend = LocalFilesystemRegistryBackend(registry_dir=root / "models" / "registry", project_root=root)

    p1 = root / "models" / "phase4" / "linear" / "us_aqi" / "ridge_raw.joblib"
    p_sin = root / "models" / "phase4" / "tree" / "wind_direction_10m" / "hist_gbr_sin.joblib"
    p_cos = root / "models" / "phase4" / "tree" / "wind_direction_10m" / "hist_gbr_cos.joblib"
    _write_dummy_joblib(p1, 1.0)
    _write_dummy_joblib(p_sin, 2.0)
    _write_dummy_joblib(p_cos, 3.0)

    backend.register_version(
        ModelVersionRecord(
            model_name="us_aqi__linear__ridge_raw",
            version="1.0.0",
            target="us_aqi",
            model_family=ModelFamily.LINEAR,
            estimator_type="Ridge",
            artifacts=(build_artifact_record(p1, component="primary", project_root=root),),
            selection_role=SelectionRole.REFERENCE,
        )
    )
    backend.register_version(
        ModelVersionRecord(
            model_name="wind_direction_10m__tree__hist_gbr_sincos",
            version="1.0.0",
            target="wind_direction_10m",
            model_family=ModelFamily.TREE,
            estimator_type="2x HistGradientBoostingRegressor (sin, cos)",
            artifacts=(
                build_artifact_record(p_sin, component="sin", project_root=root),
                build_artifact_record(p_cos, component="cos", project_root=root),
            ),
            selection_role=SelectionRole.PRIMARY,
        )
    )
    backend.register_version(
        ModelVersionRecord(
            model_name="uv_index__baseline__seasonal_naive_24h",
            version="1.0.0",
            target="uv_index",
            model_family=ModelFamily.BASELINE,
            estimator_type="SeasonalNaive24h",
            artifacts=(),
            selection_role=SelectionRole.BENCHMARK_MAE_CONTENDER,
        )
    )
    return backend


class TestArtifactPackager(unittest.TestCase):
    """Verify determinism, manifest accuracy, and security checks of Step 5B packager."""

    def test_01_deterministic_packaging_and_manifest_correctness(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _setup_synthetic_registry(root)

            res1 = package_frozen_artifacts(
                backend=backend,
                project_root=root,
                bundle_version="1.0.0",
                archive_dir=root / "dist_1",
                manifest_path=root / "manifest_1.json",
                expected_artifact_count=3,
            )
            time.sleep(1.1)  # Ensure wall-clock second advances before second archive run
            res2 = package_frozen_artifacts(
                backend=backend,
                project_root=root,
                bundle_version="1.0.0",
                archive_dir=root / "dist_2",
                manifest_path=root / "manifest_2.json",
                expected_artifact_count=3,
            )

            self.assertEqual(res1.archive_sha256, res2.archive_sha256)
            self.assertEqual(res1.archive_size_bytes, res2.archive_size_bytes)
            self.assertEqual(res1.total_artifacts, 3)
            self.assertEqual(res1.verified_extracted_count, 3)
            self.assertEqual(res1.archive_path.read_bytes(), res2.archive_path.read_bytes())

            manifest = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["bundle_version"], "1.0.0")
            self.assertEqual(manifest["archive_name"], "phase4-artifacts-v1.0.0.tar.gz")
            self.assertEqual(manifest["archive_sha256"], res1.archive_sha256)
            self.assertEqual(manifest["total_artifacts"], 3)
            self.assertEqual(manifest["total_uncompressed_bytes"], res1.total_uncompressed_bytes)
            self.assertIn("github_release_attachment", manifest)

            paths = [item["artifact_path"] for item in manifest["artifacts"]]
            self.assertEqual(paths, sorted(paths))
            self.assertEqual(
                {item["component"] for item in manifest["artifacts"]},
                {"primary", "sin", "cos"},
            )

            # Original files were never overwritten during verification
            for item in manifest["artifacts"]:
                orig_sha, orig_size = compute_file_sha256(root / item["artifact_path"])
                self.assertEqual(orig_sha, item["sha256"])
                self.assertEqual(orig_size, item["size_bytes"])

    def test_02_missing_artifact_and_source_checksum_mismatch_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _setup_synthetic_registry(root)

            # Missing artifact file
            missing_target = root / "models" / "phase4" / "linear" / "us_aqi" / "ridge_raw.joblib"
            orig_bytes = missing_target.read_bytes()
            missing_target.unlink()
            with self.assertRaises(FileNotFoundError):
                package_frozen_artifacts(
                    backend=backend,
                    project_root=root,
                    expected_artifact_count=3,
                )

            # Source checksum mismatch (same file restored then corrupted)
            missing_target.write_bytes(b"tampered" + orig_bytes[8:])
            with self.assertRaises(ArtifactIntegrityError):
                package_frozen_artifacts(
                    backend=backend,
                    project_root=root,
                    expected_artifact_count=3,
                )

    def test_03_unexpected_archive_member_and_extracted_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _setup_synthetic_registry(root)
            res = package_frozen_artifacts(
                backend=backend,
                project_root=root,
                expected_artifact_count=3,
            )

            # Build tampered tar.gz containing an extra unexpected member
            extra_file = root / "unexpected.txt"
            extra_file.write_text("surprise", encoding="utf-8")
            tampered_arch = root / "dist" / "tampered_extra.tar.gz"
            with tarfile.open(res.archive_path, "r:gz") as src_tar:
                with tarfile.open(tampered_arch, "w:gz") as dst_tar:
                    for m in src_tar.getmembers():
                        dst_tar.addfile(m, src_tar.extractfile(m))
                    dst_tar.add(extra_file, arcname="models/phase4/unexpected.txt")

            tampered_sha, tampered_size = compute_file_sha256(tampered_arch)
            manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            manifest["archive_sha256"] = tampered_sha
            manifest["archive_size_bytes"] = tampered_size

            with self.assertRaises(ArtifactIntegrityError) as ctx_extra:
                verify_artifact_archive(tampered_arch, manifest)
            self.assertIn("unexpected", str(ctx_extra.exception).lower())

            # Archive checksum mismatch when manifest expects original archive SHA
            with self.assertRaises(ArtifactIntegrityError):
                verify_artifact_archive(tampered_arch, res.manifest_path)

            # Extracted file content tampering with archive hash updated to match tampered archive
            tampered_content_arch = root / "dist" / "tampered_content.tar.gz"
            corrupt_blob = root / "corrupt.joblib"
            corrupt_blob.write_bytes(b"corrupted-payload")
            with tarfile.open(tampered_content_arch, "w:gz") as dst_tar:
                for item in manifest["artifacts"]:
                    if item["component"] == "primary":
                        info = tarfile.TarInfo(item["artifact_path"])
                        info.size = corrupt_blob.stat().st_size
                        with corrupt_blob.open("rb") as h:
                            dst_tar.addfile(info, h)
                    else:
                        p = root / item["artifact_path"]
                        info = tarfile.TarInfo(item["artifact_path"])
                        info.size = p.stat().st_size
                        with p.open("rb") as h:
                            dst_tar.addfile(info, h)

            c_sha, c_size = compute_file_sha256(tampered_content_arch)
            manifest["archive_sha256"] = c_sha
            manifest["archive_size_bytes"] = c_size
            with self.assertRaises(ArtifactIntegrityError) as ctx_corrupt:
                verify_artifact_archive(tampered_content_arch, manifest)
            self.assertIn("extracted artifact mismatch", str(ctx_corrupt.exception).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
