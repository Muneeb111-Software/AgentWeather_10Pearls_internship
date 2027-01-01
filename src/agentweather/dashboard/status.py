"""Read-only dashboard status and safe monitoring summaries."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from agentweather.monitoring_metrics import ForecastMetricsRecorder
from agentweather.registry.local_backend import LocalFilesystemRegistryBackend


def load_registry_summary(root: Path) -> dict[str, Any]:
    """Read registry metadata only; never load or promote model artifacts."""
    project = root.resolve()
    registry_dir = project / "models" / "registry"
    if not (registry_dir / "registry_index.json").is_file():
        return {
            "available": False,
            "total_versions": 0,
            "status_counts": {},
            "error": "registry index is not available",
        }
    try:
        records = LocalFilesystemRegistryBackend(
            registry_dir=registry_dir,
            project_root=project,
        ).list_versions()
    except (OSError, TypeError, ValueError) as exc:
        return {
            "available": False,
            "total_versions": 0,
            "status_counts": {},
            "error": type(exc).__name__,
        }

    status_counts = Counter(record.status.value for record in records)
    return {
        "available": True,
        "total_versions": len(records),
        "status_counts": dict(status_counts),
        "approved_count": status_counts.get("approved", 0),
        "candidate_count": status_counts.get("candidate", 0),
        "archived_count": status_counts.get("archived", 0),
    }


def live_forecast_status(registry: Mapping[str, Any]) -> str:
    """Describe why this read-only dashboard does not expose live forecasts."""
    if not registry.get("available"):
        return "Unavailable - model registry status could not be verified."
    approved = int(registry.get("approved_count", 0))
    if approved == 0:
        candidates = int(registry.get("candidate_count", 0))
        return f"Not approved - {candidates} candidate model versions; 0 approved."
    return "Unavailable - live inputs and inference are not enabled in this dashboard."


def build_system_status(
    *,
    data_available: bool,
    registry: Mapping[str, Any],
    workflow_configured: bool,
) -> dict[str, str]:
    """Build conservative status labels without making production-readiness claims."""
    return {
        "historical_data": "Available" if data_available else "Unavailable",
        "live_forecasting": live_forecast_status(registry),
        "model_registry": (
            f"{registry.get('approved_count', 0)} approved / "
            f"{registry.get('candidate_count', 0)} candidates"
            if registry.get("available")
            else "Unavailable"
        ),
        "automation_validation": (
            "Manual offline workflow configured"
            if workflow_configured
            else "Workflow not configured"
        ),
        "deployment_readiness": "Not production-operational",
    }


def load_forecast_metrics(path: Path | str) -> dict[str, Any]:
    """Load validated forecast metrics read-only through the existing recorder."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError("Configured forecast metrics file is unavailable.")
    return ForecastMetricsRecorder(
        execution_kind="synthetic",
        storage_path=source,
    ).snapshot()


def summarize_execution_kinds(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return only aggregate synthetic/production run counts, never run IDs."""
    grouped = snapshot.get("by_execution_kind")
    if not isinstance(grouped, Mapping):
        raise ValueError("Forecast metrics lack execution-kind aggregates.")
    rows = []
    for kind in ("synthetic", "production"):
        values = grouped.get(kind)
        if not isinstance(values, Mapping):
            raise ValueError(f"Forecast metrics lack '{kind}' run aggregates.")
        rows.append(
            {
                "run_kind": kind,
                "total_runs": int(values.get("total_forecast_runs", 0)),
                "successful_runs": int(values.get("successful_forecast_runs", 0)),
                "failed_runs": int(values.get("failed_forecast_runs", 0)),
            }
        )
    return rows


def load_drift_report(path: Path | str) -> dict[str, Any]:
    """Load an explicitly supplied Phase 7C report without running detection."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError("Configured drift report is unavailable.")
    try:
        report = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Configured drift report is not valid JSON.") from exc
    if not isinstance(report, dict):
        raise ValueError("Drift report must be a JSON object.")

    metadata = report.get("reference_metadata")
    summary = report.get("summary")
    features = report.get("features")
    if (
        not isinstance(metadata, dict)
        or metadata.get("baseline_kind") not in ("synthetic", "unapproved")
        or not isinstance(summary, dict)
        or not isinstance(summary.get("drift_detected"), bool)
        or not isinstance(summary.get("feature_count"), int)
        or not isinstance(summary.get("drifted_feature_count"), int)
        or not isinstance(features, list)
        or report.get("production_reference_baseline_available") is not False
    ):
        raise ValueError("Drift report does not match the non-production Phase 7C schema.")
    return report
