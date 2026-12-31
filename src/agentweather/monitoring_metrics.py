"""Thread-safe, local monitoring metrics for AgentWeather forecast runs."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from threading import RLock
from time import perf_counter
from typing import Any, Literal

ExecutionKind = Literal["synthetic", "production"]
_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SENSITIVE_VALUE = re.compile(
    r"(?i)(?:gsk_[a-z0-9]{16,}|sk-[a-z0-9]{16,}|"
    r"gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|"
    r"xox[baprs]-[a-z0-9-]{10,}|akia[a-z0-9]{16}|"
    r"(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]|"
    r"bearer\s+\S+|[a-f0-9]{32,}|[a-z0-9+/=_-]{40,})"
)
_FAILURE_CATEGORIES = frozenset({"input_validation", "model_resolution"})
_REQUIRED_FIELDS = {
    "schema_version",
    "event",
    "timestamp_utc",
    "execution_kind",
    "outcome",
    "input_validation_failure",
    "model_resolution_failure",
}
_OPTIONAL_FIELDS = {"run_id", "duration_ms"}


def _safe_run_id(value: Any) -> str | None:
    if (
        isinstance(value, str)
        and _SAFE_RUN_ID.fullmatch(value)
        and not _SENSITIVE_VALUE.search(value)
    ):
        return value
    return None


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def _valid_duration(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _load_record(raw: str, line_number: int) -> dict[str, Any]:
    try:
        record = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid metrics JSON at line {line_number}.") from exc

    if (
        not isinstance(record, dict)
        or not _REQUIRED_FIELDS.issubset(record)
        or set(record).difference(_REQUIRED_FIELDS | _OPTIONAL_FIELDS)
        or record.get("schema_version") != 1
        or record.get("event") != "forecast_run"
        or record.get("execution_kind") not in ("synthetic", "production")
        or record.get("outcome") not in ("success", "failure")
        or type(record.get("input_validation_failure")) is not bool
        or type(record.get("model_resolution_failure")) is not bool
    ):
        raise ValueError(f"Invalid metrics record at line {line_number}.")

    timestamp = record.get("timestamp_utc")
    if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
        raise ValueError(f"Invalid UTC timestamp in metrics record at line {line_number}.")
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError(f"Invalid UTC timestamp in metrics record at line {line_number}.") from exc
    if parsed_timestamp.utcoffset() != timezone.utc.utcoffset(parsed_timestamp):
        raise ValueError(f"Invalid UTC timestamp in metrics record at line {line_number}.")

    if "run_id" in record and _safe_run_id(record["run_id"]) != record["run_id"]:
        raise ValueError(f"Invalid run ID in metrics record at line {line_number}.")
    if "duration_ms" in record and not _valid_duration(record["duration_ms"]):
        raise ValueError(f"Invalid duration in metrics record at line {line_number}.")
    return record


class ForecastMetricsRecorder:
    """Record one safe metric event per forecast run, optionally as local JSONL.

    ``execution_kind`` must be supplied explicitly so synthetic runs are never
    represented as production executions. Updates are thread-safe per instance.
    """

    def __init__(
        self,
        *,
        execution_kind: ExecutionKind,
        storage_path: str | Path | None = None,
    ) -> None:
        if execution_kind not in ("synthetic", "production"):
            raise ValueError("execution_kind must be 'synthetic' or 'production'.")
        self._execution_kind = execution_kind
        self._storage_path = Path(storage_path) if storage_path is not None else None
        self._lock = RLock()
        self._records: list[dict[str, Any]] = []
        self._seen_run_ids: set[str] = set()
        self._started_at: dict[str, float] = {}
        self._failure_categories: dict[str, set[str]] = {}
        if self._storage_path is not None and self._storage_path.exists():
            try:
                lines = self._storage_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise OSError("Unable to read forecast metrics storage.") from exc
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                record = _load_record(line, line_number)
                run_id = record.get("run_id")
                if run_id is not None and run_id in self._seen_run_ids:
                    raise ValueError(f"Duplicate run ID in metrics storage at line {line_number}.")
                self._records.append(record)
                if run_id is not None:
                    self._seen_run_ids.add(run_id)

    def start_run(self, run_id: Any) -> bool:
        """Start duration tracking for a safe, unique run ID."""
        safe_id = _safe_run_id(run_id)
        if safe_id is None:
            return False
        try:
            with self._lock:
                if safe_id in self._seen_run_ids or safe_id in self._started_at:
                    return False
                self._started_at[safe_id] = perf_counter()
                self._failure_categories[safe_id] = set()
            return True
        except Exception:
            return False

    def note_failure(self, run_id: Any, category: str) -> bool:
        """Mark a known failure category without retaining exception text."""
        safe_id = _safe_run_id(run_id)
        if safe_id is None or category not in _FAILURE_CATEGORIES:
            return False
        try:
            with self._lock:
                if safe_id in self._seen_run_ids:
                    return False
                self._failure_categories.setdefault(safe_id, set()).add(category)
            return True
        except Exception:
            return False

    def finish_run(self, run_id: Any, *, success: bool) -> bool:
        """Record a terminal graph outcome; missing IDs safely omit dedupe and duration."""
        if not isinstance(success, bool):
            return False
        safe_id = _safe_run_id(run_id)
        duration_ms: float | None = None
        categories: set[str] = set()
        try:
            with self._lock:
                if safe_id is not None:
                    started_at = self._started_at.pop(safe_id, None)
                    if started_at is not None:
                        duration_ms = max(0.0, (perf_counter() - started_at) * 1000.0)
                    categories = self._failure_categories.pop(safe_id, set())
                return self.record_run(
                    outcome="success" if success else "failure",
                    run_id=safe_id,
                    duration_ms=duration_ms,
                    input_validation_failure="input_validation" in categories,
                    model_resolution_failure="model_resolution" in categories,
                )
        except Exception:
            return False

    def record_run(
        self,
        *,
        outcome: Literal["success", "failure"],
        run_id: Any = None,
        duration_ms: int | float | None = None,
        input_validation_failure: bool = False,
        model_resolution_failure: bool = False,
    ) -> bool:
        """Record a completed run, returning False for invalid or unavailable metrics."""
        if outcome not in ("success", "failure"):
            return False
        if not isinstance(input_validation_failure, bool) or not isinstance(
            model_resolution_failure, bool
        ):
            return False
        if duration_ms is not None and not _valid_duration(duration_ms):
            return False

        safe_id = _safe_run_id(run_id)
        record: dict[str, Any] = {
            "schema_version": 1,
            "event": "forecast_run",
            "timestamp_utc": _utc_timestamp(),
            "execution_kind": self._execution_kind,
            "outcome": outcome,
            "input_validation_failure": input_validation_failure,
            "model_resolution_failure": model_resolution_failure,
        }
        if safe_id is not None:
            record["run_id"] = safe_id
        if duration_ms is not None:
            record["duration_ms"] = float(duration_ms)

        try:
            serialized = json.dumps(
                record,
                ensure_ascii=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            with self._lock:
                if safe_id is not None and safe_id in self._seen_run_ids:
                    return False
                if self._storage_path is not None:
                    self._storage_path.parent.mkdir(parents=True, exist_ok=True)
                    with self._storage_path.open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(serialized + "\n")
                self._records.append(record)
                if safe_id is not None:
                    self._seen_run_ids.add(safe_id)
            return True
        except (OSError, TypeError, ValueError):
            return False
        except Exception:
            return False

    @property
    def records(self) -> list[dict[str, Any]]:
        """Return copies of all loaded and recorded per-run metric events."""
        with self._lock:
            return [dict(record) for record in self._records]

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-compatible counters and per-run outcomes."""
        with self._lock:
            records = [dict(record) for record in self._records]
        durations = [record["duration_ms"] for record in records if "duration_ms" in record]
        by_execution_kind = {
            kind: {
                "total_forecast_runs": sum(
                    record["execution_kind"] == kind for record in records
                ),
                "successful_forecast_runs": sum(
                    record["execution_kind"] == kind and record["outcome"] == "success"
                    for record in records
                ),
                "failed_forecast_runs": sum(
                    record["execution_kind"] == kind and record["outcome"] == "failure"
                    for record in records
                ),
            }
            for kind in ("synthetic", "production")
        }
        return {
            "total_forecast_runs": len(records),
            "successful_forecast_runs": sum(record["outcome"] == "success" for record in records),
            "failed_forecast_runs": sum(record["outcome"] == "failure" for record in records),
            "input_validation_failures": sum(
                record["input_validation_failure"] for record in records
            ),
            "model_resolution_failures": sum(
                record["model_resolution_failure"] for record in records
            ),
            "total_duration_ms": float(sum(durations)),
            "by_execution_kind": by_execution_kind,
            "records": records,
        }

    def to_json(self) -> str:
        """Serialize the current counters and outcomes as compact JSON."""
        return json.dumps(self.snapshot(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
