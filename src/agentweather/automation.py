"""Offline project validation runner; does not execute forecasting pipelines."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any, BinaryIO

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.structured_logging import configure_structured_logger, log_event


def _utc_timestamp(value: datetime | None = None) -> str:
    timestamp = datetime.now(timezone.utc) if value is None else value
    if not isinstance(timestamp, datetime):
        raise TypeError("timestamp must be a datetime.")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware.")
    return timestamp.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def _default_lock_path(project_root: Path) -> Path:
    key = hashlib.sha256(str(project_root).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"agentweather-automation-{key}.lock"


@dataclass(frozen=True)
class AutomationConfig:
    project_root: Path
    python_executable: Path = Path(sys.executable)
    lock_file: Path | None = None
    log_file: Path | None = None
    dry_run: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.project_root, Path):
            raise TypeError("project_root must be a pathlib.Path.")
        if not isinstance(self.python_executable, Path):
            raise TypeError("python_executable must be a pathlib.Path.")
        if type(self.dry_run) is not bool:
            raise TypeError("dry_run must be a boolean.")
        for field_name in ("lock_file", "log_file"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, Path):
                raise TypeError(f"{field_name} must be a pathlib.Path when supplied.")

        root = self.project_root.resolve()
        executable = self.python_executable.resolve()
        lock_file = (
            self.lock_file.resolve()
            if self.lock_file is not None
            else _default_lock_path(root)
        )
        log_file = self.log_file.resolve() if self.log_file is not None else None

        if not root.is_dir() or not (root / "tests").is_dir():
            raise ValueError("project_root must contain the project's tests directory.")
        if not executable.is_file():
            raise ValueError("python_executable must point to an existing file.")
        configured_paths = [lock_file]
        if log_file is not None:
            configured_paths.append(log_file)
        if len(set(configured_paths)) != len(configured_paths):
            raise ValueError("lock_file and log_file must be distinct paths.")

        object.__setattr__(self, "project_root", root)
        object.__setattr__(self, "python_executable", executable)
        object.__setattr__(self, "lock_file", lock_file)
        object.__setattr__(self, "log_file", log_file)


class AutomationAlreadyRunning(RuntimeError):
    """Raised when another offline validation run holds the project lock."""


class _RunLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._stream: BinaryIO | None = None

    def __enter__(self) -> _RunLock:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self._path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._stream.seek(0, os.SEEK_END)
                if self._stream.tell() == 0:
                    self._stream.write(b"\0")
                    self._stream.flush()
                self._stream.seek(0)
                msvcrt.locking(self._stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(
                    self._stream.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
        except OSError as exc:
            self._stream.close()
            self._stream = None
            if _is_lock_contention(exc):
                raise AutomationAlreadyRunning(
                    "Another offline validation run is already active."
                ) from exc
            raise
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


def _is_lock_contention(error: OSError) -> bool:
    return error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or getattr(
        error, "winerror", None
    ) in (33, 36)


def _commands(config: AutomationConfig) -> tuple[tuple[str, list[str]], ...]:
    python = str(config.python_executable)
    return (
        ("dependency_check", [python, "-m", "pip", "check"]),
        (
            "unit_tests",
            [python, "-m", "unittest", "discover", "-s", "tests", "-v"],
        ),
    )


def execute_automation(config: AutomationConfig) -> dict[str, Any]:
    """Run offline dependency and unit-test checks and return a JSON-ready summary."""
    logger = configure_structured_logger(
        logger_name="agentweather.automation",
        log_file=config.log_file,
        console=True,
    )
    started_at = datetime.now(timezone.utc)
    run_id = (
        f"automation-{started_at.strftime('%Y%m%dT%H%M%S%fZ')}-"
        f"{os.getpid()}"
    )
    commands = _commands(config)

    if config.dry_run:
        outcome_logged = log_event(
            logger,
            event="automation.dry_run",
            component="automation",
            run_id=run_id,
            outcome="planned",
        )
        return {
            "run_id": run_id,
            "mode": "offline_validation",
            "status": "dry_run",
            "dry_run": True,
            "started_at_utc": _utc_timestamp(started_at),
            "finished_at_utc": _utc_timestamp(),
            "steps": [
                {"name": name, "status": "planned", "command": command}
                for name, command in commands
            ],
            "outcome_logged": outcome_logged,
            "exit_code": 0,
        }

    steps: list[dict[str, Any]] = []
    try:
        with _RunLock(config.lock_file):
            log_event(
                logger,
                event="automation.run_started",
                component="automation",
                run_id=run_id,
                outcome="started",
            )
            for name, command in commands:
                step_started = datetime.now(timezone.utc)
                timer = perf_counter()
                log_event(
                    logger,
                    event="automation.step_started",
                    component="automation",
                    run_id=run_id,
                    outcome="started",
                )
                step: dict[str, Any] = {
                    "name": name,
                    "command": command,
                    "started_at_utc": _utc_timestamp(step_started),
                }
                try:
                    completed = subprocess.run(
                        command,
                        cwd=config.project_root,
                        check=False,
                    )
                    return_code = completed.returncode
                    step["return_code"] = return_code
                    step["status"] = "passed" if return_code == 0 else "failed"
                except OSError as exc:
                    step["return_code"] = None
                    step["status"] = "failed"
                    step["error"] = f"{type(exc).__name__}: {exc}"

                step["finished_at_utc"] = _utc_timestamp()
                step["duration_ms"] = max(0.0, (perf_counter() - timer) * 1000.0)
                steps.append(step)
                log_event(
                    logger,
                    event="automation.step_completed",
                    component="automation",
                    run_id=run_id,
                    outcome="success" if step["status"] == "passed" else "failure",
                    duration_ms=step["duration_ms"],
                )

            passed = all(step["status"] == "passed" for step in steps)
            status = "success" if passed else "failed"
            exit_code = 0 if status == "success" else 1
            finished_at = datetime.now(timezone.utc)
            outcome_logged = log_event(
                logger,
                event="automation.run_completed",
                component="automation",
                run_id=run_id,
                outcome=status,
                duration_ms=max(
                    0.0,
                    (finished_at - started_at).total_seconds() * 1000.0,
                ),
            )
            summary = {
                "run_id": run_id,
                "mode": "offline_validation",
                "status": status,
                "dry_run": False,
                "started_at_utc": _utc_timestamp(started_at),
                "finished_at_utc": _utc_timestamp(finished_at),
                "steps": steps,
                "outcome_logged": outcome_logged,
                "exit_code": exit_code,
            }
            return summary
    except AutomationAlreadyRunning:
        outcome_logged = log_event(
            logger,
            event="automation.run_skipped",
            component="automation",
            run_id=run_id,
            outcome="already_running",
            level=30,
        )
        return {
            "run_id": run_id,
            "mode": "offline_validation",
            "status": "already_running",
            "dry_run": False,
            "started_at_utc": _utc_timestamp(started_at),
            "finished_at_utc": _utc_timestamp(),
            "steps": steps,
            "outcome_logged": outcome_logged,
            "exit_code": 2,
        }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Run offline AgentWeather dependency and unit-test validation."
    )
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--lock-file", type=Path)
    parser.add_argument("--log-file", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned offline checks without executing them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        config = AutomationConfig(
            project_root=args.project_root,
            python_executable=args.python,
            lock_file=args.lock_file,
            log_file=args.log_file,
            dry_run=args.dry_run,
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid automation configuration: {exc}") from exc

    summary = execute_automation(config)
    print(json.dumps(summary, ensure_ascii=True, separators=(",", ":"), allow_nan=False))
    return int(summary["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
