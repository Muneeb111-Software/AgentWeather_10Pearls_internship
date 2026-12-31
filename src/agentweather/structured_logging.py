"""Safe JSON event logging for AgentWeather components."""

from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import sys
from threading import RLock
from typing import Any

DEFAULT_LOGGER_NAME = "agentweather.structured"
_HANDLER_MARKER = "_agentweather_structured_handler"
_CONFIGURE_LOCK = RLock()
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SENSITIVE_PATTERN = re.compile(
    r"(?i)(?:gsk_[a-z0-9]{16,}|sk-[a-z0-9]{16,}|"
    r"(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]|bearer\s+\S+)"
)


def _is_safe_identifier(value: Any, *, run_id: bool = False) -> bool:
    if not isinstance(value, str):
        return False
    pattern = _RUN_ID_PATTERN if run_id else _IDENTIFIER_PATTERN
    return bool(pattern.fullmatch(value)) and not _SENSITIVE_PATTERN.search(value)


def _timestamp_utc(created: Any) -> str:
    try:
        timestamp = datetime.fromtimestamp(float(created), tz=timezone.utc)
    except (OverflowError, OSError, TypeError, ValueError):
        timestamp = datetime.now(timezone.utc)
    return timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _valid_duration(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


class JsonEventFormatter(logging.Formatter):
    """Serialize only the approved structured event fields; omit log messages."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event_name", None)
        component = getattr(record, "component", None)
        payload: dict[str, Any] = {
            "timestamp_utc": _timestamp_utc(record.created),
            "level": record.levelname,
            "event": event if _is_safe_identifier(event) else "log.record",
            "component": (
                component if _is_safe_identifier(component) else "structured_logging"
            ),
        }

        run_id = getattr(record, "run_id", None)
        if _is_safe_identifier(run_id, run_id=True):
            payload["run_id"] = run_id

        outcome = getattr(record, "outcome", None)
        if _is_safe_identifier(outcome):
            payload["outcome"] = outcome

        duration_ms = getattr(record, "duration_ms", None)
        if _valid_duration(duration_ms):
            payload["duration_ms"] = duration_ms

        return json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def configure_structured_logger(
    *,
    logger_name: str = DEFAULT_LOGGER_NAME,
    level: int = logging.INFO,
    log_file: str | Path | None = None,
    console: bool = True,
) -> logging.Logger:
    """Configure JSON console and optional local-file handlers without duplication."""
    if not _is_safe_identifier(logger_name):
        raise ValueError("logger_name must be a safe identifier.")
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError("level must be a logging integer level.")
    if not isinstance(console, bool):
        raise ValueError("console must be a boolean.")

    logger = logging.getLogger(logger_name)
    with _CONFIGURE_LOCK:
        logger.setLevel(level)
        logger.propagate = False
        for handler in tuple(logger.handlers):
            if getattr(handler, _HANDLER_MARKER, False):
                logger.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass

        if console:
            _add_json_handler(logger, logging.StreamHandler(sys.stderr))

        if log_file is not None:
            try:
                path = Path(log_file)
                path.parent.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(path, encoding="utf-8")
                _add_json_handler(logger, file_handler)
            except (OSError, TypeError, ValueError):
                if console:
                    log_event(
                        logger,
                        event="logging.file_handler_unavailable",
                        component="structured_logging",
                        outcome="degraded",
                        level=logging.WARNING,
                    )

        if not logger.handlers:
            null_handler = logging.NullHandler()
            setattr(null_handler, _HANDLER_MARKER, True)
            logger.addHandler(null_handler)
    return logger


def _add_json_handler(logger: logging.Logger, handler: logging.Handler) -> None:
    handler.setFormatter(JsonEventFormatter())
    setattr(handler, _HANDLER_MARKER, True)
    logger.addHandler(handler)


def log_event(
    logger: logging.Logger,
    *,
    event: str,
    component: str,
    run_id: str | None = None,
    outcome: str | None = None,
    duration_ms: int | float | None = None,
    level: int = logging.INFO,
) -> bool:
    """Emit a safe event, returning False rather than propagating logging failures."""
    try:
        if not _is_safe_identifier(event):
            return False
        if not _is_safe_identifier(component):
            return False
        if run_id is not None and not _is_safe_identifier(run_id, run_id=True):
            return False
        if outcome is not None and not _is_safe_identifier(outcome):
            return False
        if duration_ms is not None and not _valid_duration(duration_ms):
            return False
        if isinstance(level, bool) or not isinstance(level, int):
            return False

        structured_fields: dict[str, Any] = {
            "event_name": event,
            "component": component,
        }
        if run_id is not None:
            structured_fields["run_id"] = run_id
        if outcome is not None:
            structured_fields["outcome"] = outcome
        if duration_ms is not None:
            structured_fields["duration_ms"] = duration_ms

        logger.log(level, "structured_event", extra=structured_fields)
        return True
    except Exception:
        # Logging is best-effort and must not interrupt forecast execution.
        return False
