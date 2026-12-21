"""Synthetic unit tests for Phase 5 Step 5C artifact hydration / synchronization."""

from functools import partial
import http.server
import io
import json
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.registry import (  # noqa: E402
    ArtifactIntegrityError,
    LocalFilesystemRegistryBackend,
    ModelFamily,
    ModelVersionRecord,
    RegistryStatus,
    RegistryValidationError,
    SelectionRole,
    build_artifact_record,
    check_hydration_status,
    compute_file_sha256,
    hydrate_artifacts,
    package_frozen_artifacts,
)
from agentweather.registry.artifact_sync import main as sync_cli_main  # noqa: E402


def _save_dummy_ridge(path: Path, slope: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.array([[0.0], [1.0], [2.0]])
    y = slope * x.ravel() + 0.5
    joblib.dump(Ridge(alpha=1.0).fit(x, y), path)


def _create_synthetic_bundle(src_root: Path) -> tuple[Path, Path, dict[str, bytes]]:
    """Build synthetic registry, 2 artifacts, deterministic archive, and manifest."""
    backend = LocalFilesystemRegistryBackend(
        registry_dir=src_root / "models" / "registry",
        project_root=src_root,
    )
    a1 = src_root / "models" / "phase4" / "linear" / "us_aqi" / "ridge_raw.joblib"
    a2 = src_root / "models" / "phase4" / "tree" / "temperature_2m" / "hist_gbr_raw.joblib"
    _save_dummy_ridge(a1, 1.0)
    _save_dummy_ridge(a2, 2.0)

    raw_bytes = {
        "models/phase4/linear/us_aqi/ridge_raw.joblib": a1.read_bytes(),
        "models/phase4/tree/temperature_2m/hist_gbr_raw.joblib": a2.read_bytes(),
    }

    backend.register_version(
        ModelVersionRecord(
            model_name="us_aqi__linear__ridge_raw",
            version="1.0.0",
            target="us_aqi",
            model_family=ModelFamily.LINEAR,
            estimator_type="Ridge",
            artifacts=(build_artifact_record(a1, component="primary", project_root=src_root),),
            selection_role=SelectionRole.REFERENCE,
        )
    )
    backend.register_version(
        ModelVersionRecord(
            model_name="temperature_2m__tree__hist_gbr_raw",
            version="1.0.0",
            target="temperature_2m",
            model_family=ModelFamily.TREE,
            estimator_type="HistGradientBoostingRegressor",
            artifacts=(build_artifact_record(a2, component="primary", project_root=src_root),),
            selection_role=SelectionRole.PRIMARY,
        )
    )

    pkg = package_frozen_artifacts(
        backend=backend,
        project_root=src_root,
        bundle_version="1.0.0",
        archive_dir=src_root / "dist",
        manifest_path=src_root / "models" / "registry" / "artifact_manifest.json",
        expected_artifact_count=2,
    )
    return pkg.archive_path, pkg.manifest_path, raw_bytes


def _write_custom_tar_gz(archive_path: Path, members: list[tuple[tarfile.TarInfo, bytes]]) -> tuple[str, int]:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for info, payload in members:
            bio = io.BytesIO(payload)
            if info.isreg():
                info.size = len(payload)
                tar.addfile(info, bio)
            else:
                tar.addfile(info)
    return compute_file_sha256(archive_path)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class TestArtifactSync(unittest.TestCase):
    """Verify safe fresh-clone hydration, HTTP/local modes, and adversarial archive rejection."""

    def test_01_valid_offline_and_http_hydration_keeps_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            src_root = root / "src_repo"
            archive_path, manifest_path, expected_bytes = _create_synthetic_bundle(src_root)

            # Hydrate into an empty fresh clone directory (no .joblib files present)
            clone_offline = root / "clone_offline"
            clone_offline.mkdir()
            status_before = check_hydration_status(manifest_path, project_root=clone_offline)
            self.assertFalse(status_before.is_fully_hydrated)
            self.assertEqual(len(status_before.missing_paths), 2)

            res = hydrate_artifacts(
                manifest_path=manifest_path,
                project_root=clone_offline,
                archive_path=archive_path,
            )
            self.assertEqual(res.source_kind, "local_archive")
            self.assertEqual(res.restored_count, 2)
            self.assertEqual(res.verified_total_count, 2)
            for rel_p, blob in expected_bytes.items():
                self.assertEqual((clone_offline / rel_p).read_bytes(), blob)

            # Repeat run treats existing valid files as already hydrated without overwriting
            res_repeat = hydrate_artifacts(
                manifest_path=manifest_path,
                project_root=clone_offline,
                archive_path=archive_path,
            )
            self.assertEqual(res_repeat.source_kind, "already_hydrated")
            self.assertEqual(res_repeat.already_hydrated_count, 2)
            self.assertEqual(res_repeat.restored_count, 0)

            # Hydrate over local HTTP server simulating GitHub Release asset download
            clone_http = root / "clone_http"
            clone_http.mkdir()
            handler = partial(_QuietHandler, directory=str(archive_path.parent))
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{port}/{archive_path.name}"
                res_http = hydrate_artifacts(
                    manifest_path=manifest_path,
                    project_root=clone_http,
                    archive_url=url,
                )
                self.assertEqual(res_http.source_kind, "remote_url")
                self.assertEqual(res_http.restored_count, 2)
                for rel_p, blob in expected_bytes.items():
                    self.assertEqual((clone_http / rel_p).read_bytes(), blob)
            finally:
                server.shutdown()
                server.server_close()

            # Registry records remain untouched at status=candidate
            src_backend = LocalFilesystemRegistryBackend(
                registry_dir=src_root / "models" / "registry",
                project_root=src_root,
            )
            self.assertTrue(
                all(r.status == RegistryStatus.CANDIDATE for r in src_backend.list_versions())
            )

    def test_02_missing_archive_and_archive_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            src_root = root / "src_repo"
            archive_path, manifest_path, _ = _create_synthetic_bundle(src_root)
            clone = root / "clone"
            clone.mkdir()

            with self.assertRaises(FileNotFoundError):
                hydrate_artifacts(
                    manifest_path=manifest_path,
                    project_root=clone,
                    archive_path=root / "missing.tar.gz",
                )

            bad_arch = root / "bad.tar.gz"
            bad_arch.write_bytes(archive_path.read_bytes() + b"corrupt-tail")
            with self.assertRaises(ArtifactIntegrityError):
                hydrate_artifacts(
                    manifest_path=manifest_path,
                    project_root=clone,
                    archive_path=bad_arch,
                )

            # Invalid URL scheme rejected cleanly
            with self.assertRaises(ValueError):
                hydrate_artifacts(
                    manifest_path=manifest_path,
                    project_root=clone,
                    archive_url="file:///tmp/test.tar.gz",
                )

    def test_03_invalid_manifest_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, manifest_path, _ = _create_synthetic_bundle(root / "src_repo")
            valid = json.loads(manifest_path.read_text(encoding="utf-8"))
            clone = root / "clone"
            clone.mkdir()

            # 1. Malformed JSON
            bad_json = root / "bad.json"
            bad_json.write_text("{broken json", encoding="utf-8")
            with self.assertRaises(RegistryValidationError):
                check_hydration_status(bad_json, project_root=clone)

            # 2. Traversal path inside manifest
            m_trav = json.loads(json.dumps(valid))
            m_trav["artifacts"][0]["artifact_path"] = "../escape.joblib"
            p_trav = root / "trav.json"
            p_trav.write_text(json.dumps(m_trav), encoding="utf-8")
            with self.assertRaises(ArtifactIntegrityError):
                check_hydration_status(p_trav, project_root=clone)

            # 3. Wrong total_artifacts count
            m_cnt = json.loads(json.dumps(valid))
            m_cnt["total_artifacts"] = 99
            p_cnt = root / "cnt.json"
            p_cnt.write_text(json.dumps(m_cnt), encoding="utf-8")
            with self.assertRaises(RegistryValidationError):
                check_hydration_status(p_cnt, project_root=clone)

    def test_04_rejects_traversal_symlinks_hardlinks_duplicates_and_unexpected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, manifest_path, blobs = _create_synthetic_bundle(root / "src_repo")
            base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            p1, p2 = sorted(blobs.keys())
            clone = root / "clone"
            clone.mkdir()

            # Helper to update manifest archive sha/size to test member checks past outer digest
            def _check_bad_tar(members: list[tuple[tarfile.TarInfo, bytes]], label: str) -> None:
                arch = root / f"{label}.tar.gz"
                sha, sz = _write_custom_tar_gz(arch, members)
                m_copy = json.loads(json.dumps(base_manifest))
                m_copy["archive_sha256"] = sha
                m_copy["archive_size_bytes"] = sz
                mp = root / f"{label}_manifest.json"
                mp.write_text(json.dumps(m_copy), encoding="utf-8")
                with self.assertRaises(ArtifactIntegrityError, msg=f"Failed to reject {label}"):
                    hydrate_artifacts(manifest_path=mp, project_root=clone, archive_path=arch)
                # Ensure destination clone stayed completely empty
                self.assertEqual(list(clone.rglob("*")), [])

            i1 = tarfile.TarInfo(p1)
            i2 = tarfile.TarInfo(p2)

            # 1. Traversal member path
            i_trav = tarfile.TarInfo("../evil.joblib")
            _check_bad_tar([(i_trav, b"x"), (i2, blobs[p2])], "traversal")

            # 2. Symlink member
            i_sym = tarfile.TarInfo(p1)
            i_sym.type = tarfile.SYMTYPE
            i_sym.linkname = "/etc/passwd"
            _check_bad_tar([(i_sym, b""), (i2, blobs[p2])], "symlink")

            # 3. Hard link member
            i_lnk = tarfile.TarInfo(p1)
            i_lnk.type = tarfile.LNKTYPE
            i_lnk.linkname = p2
            _check_bad_tar([(i_lnk, b""), (i2, blobs[p2])], "hardlink")

            # 4. Duplicate member
            _check_bad_tar([(i1, blobs[p1]), (i1, blobs[p1])], "duplicate")

            # 5. Unexpected extra file
            i_extra = tarfile.TarInfo("models/phase4/extra.joblib")
            _check_bad_tar([(i1, blobs[p1]), (i2, blobs[p2]), (i_extra, b"extra")], "unexpected")

    def test_05_existing_mismatched_file_never_overwritten_and_partial_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive_path, manifest_path, expected_bytes = _create_synthetic_bundle(root / "src_repo")
            first_rel = sorted(expected_bytes.keys())[0]

            # Existing mismatched file triggers ArtifactIntegrityError and preserves disk content
            clone_conflict = root / "clone_conflict"
            conflict_file = clone_conflict / first_rel
            conflict_file.parent.mkdir(parents=True, exist_ok=True)
            conflict_file.write_bytes(b"user-modified-content")

            with self.assertRaises(ArtifactIntegrityError):
                hydrate_artifacts(
                    manifest_path=manifest_path,
                    project_root=clone_conflict,
                    archive_path=archive_path,
                )
            self.assertEqual(conflict_file.read_bytes(), b"user-modified-content")

            # Partial failure during copy on 2nd artifact rolls back 1st newly written file
            clone_partial = root / "clone_partial"
            clone_partial.mkdir()
            from agentweather.registry import artifact_sync as sync_mod

            real_copy = sync_mod._atomic_copy_file
            call_count = {"n": 0}

            def _flaky_copy(src: Path, dst: Path) -> None:
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise OSError("Simulated disk failure on 2nd file")
                real_copy(src, dst)

            with patch.object(sync_mod, "_atomic_copy_file", side_effect=_flaky_copy):
                with self.assertRaises(OSError):
                    hydrate_artifacts(
                        manifest_path=manifest_path,
                        project_root=clone_partial,
                        archive_path=archive_path,
                    )

            # First file must have been rolled back; zero artifacts left behind
            status_after = check_hydration_status(manifest_path, project_root=clone_partial)
            self.assertEqual(status_after.hydrated_paths, ())
            self.assertEqual(len(status_after.missing_paths), 2)

    def test_06_cli_dry_run_and_no_embedded_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive_path, manifest_path, _ = _create_synthetic_bundle(root / "src_repo")
            clone = root / "clone_cli"
            clone.mkdir()

            exit_code = sync_cli_main(
                [
                    "--manifest-path",
                    str(manifest_path),
                    "--project-root",
                    str(clone),
                    "--archive-path",
                    str(archive_path),
                    "--dry-run",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertEqual(list(clone.rglob("*")), [])

        src_text = Path("src/agentweather/registry/artifact_sync.py").read_text(encoding="utf-8")
        self.assertNotIn("ghp_", src_text)
        self.assertNotIn("Bearer ", src_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
