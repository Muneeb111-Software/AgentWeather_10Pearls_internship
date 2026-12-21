"""Controlled entry point to bootstrap the local Model Registry from Phase 4 outputs."""

import argparse
import sys
from pathlib import Path

from agentweather.models.config import PROJECT_ROOT
from agentweather.registry.importer import build_phase4_registry_records, import_phase4_models
from agentweather.registry.local_backend import LocalFilesystemRegistryBackend
from agentweather.registry.schema import ModelFamily, RegistryStatus


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dry-run or controlled Phase 4 registry bootstrap."""
    parser = argparse.ArgumentParser(
        description="Idempotently register existing Phase 4 models and evaluation metrics."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and validate inventory without writing any registry files.",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=None,
        help="Optional custom registry directory (defaults to <project_root>/models/registry).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run inventory verification, idempotent bootstrap, and post-import integrity checks."""
    args = parse_args(argv)
    try:
        backend = LocalFilesystemRegistryBackend(
            registry_dir=args.registry_dir,
            project_root=PROJECT_ROOT,
        )
        discovered = build_phase4_registry_records(project_root=PROJECT_ROOT)

        print("=== DISCOVERED PHASE 4 REGISTRY INVENTORY ===")
        for rec in discovered:
            print(
                f"  - {rec.model_name} v{rec.version} "
                f"[target={rec.target}, family={rec.model_family.value}, "
                f"artifacts={len(rec.artifacts)}, test_metrics={rec.test_metrics is not None}, "
                f"role={rec.selection_role.value if rec.selection_role else 'none'}]"
            )

        summary = import_phase4_models(backend=backend, project_root=PROJECT_ROOT, dry_run=args.dry_run)
        print(
            f"\nSummary (dry_run={summary.dry_run}): "
            f"linear={summary.discovered_linear_count}, tree={summary.discovered_tree_count}, "
            f"baseline={summary.discovered_baseline_count}, logical={summary.discovered_logical_count}, "
            f"artifacts={summary.discovered_artifact_count}, "
            f"registered={summary.registered_count}, skipped_existing={summary.skipped_existing_count}"
        )

        if args.dry_run:
            return 0

        # Post-bootstrap read-only integrity checks
        all_records = backend.list_versions()
        if len(all_records) != 22:
            raise RuntimeError(f"Expected 22 registry entries after bootstrap, got {len(all_records)}.")

        verified_artifacts = 0
        for rec in all_records:
            assert backend.verify_artifacts(rec.model_name, rec.version) is True
            verified_artifacts += len(rec.artifacts)
            if rec.status != RegistryStatus.CANDIDATE:
                raise RuntimeError(f"Record {rec.model_name} unexpectedly has status={rec.status.value}.")

        wind_bundle = backend.load_model_bundle("wind_direction_10m__tree__hist_gbr_sincos", "1.0.0")
        if set(wind_bundle.estimators.keys()) != {"sin", "cos"}:
            raise RuntimeError("Composite wind_direction_10m bundle verification failed.")

        uv_base_bundle = backend.load_model_bundle("uv_index__baseline__seasonal_naive_24h", "1.0.0")
        if uv_base_bundle.estimators or uv_base_bundle.record.feature_schema is not None:
            raise RuntimeError("UV seasonal-naive baseline verification failed.")

        precip_candidates = backend.list_versions(target="precipitation", model_family=ModelFamily.LINEAR)
        if {r.source_model_name for r in precip_candidates} != {"ridge_log1p", "ridge_raw"}:
            raise RuntimeError("Precipitation co-candidate verification failed.")

        test_count = sum(1 for r in all_records if r.test_metrics is not None)
        print(
            f"Verified {len(all_records)} registry entries, {verified_artifacts} artifacts, "
            f"and {test_count} read-only test metric records under: {backend.registry_dir}"
        )
    except Exception as exc:
        print(f"Phase 4 registry bootstrap failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
