from __future__ import annotations

import logging
import logging.handlers
import sys
import threading
from pathlib import Path
from types import TracebackType
from typing import Type

from privacy_guard.utils.paths import (
    ensure_runtime_directories,
    get_log_path,
)

DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | "
    "%(threadName)s | %(name)s | %(message)s"
)

DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False
_configuration_lock = threading.Lock()


def setup_logging(
    *,
    enabled: bool = True,
    level: int | str = logging.INFO,
    log_path: str | Path | None = None,
    console: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """
    Configure Privacy Guard application logging.

    Args:
        enabled:
            Enable logging. When False, Privacy Guard logs are discarded.
        level:
            Logging level such as logging.INFO or "DEBUG".
        log_path:
            Optional custom log file path.
        console:
            Also send log messages to the terminal.
        max_bytes:
            Maximum size of one log file before rotation.
        backup_count:
            Number of rotated log files to retain.

    Returns:
        The root Privacy Guard logger.
    """
    global _configured

    privacy_logger = logging.getLogger("privacy_guard")

    with _configuration_lock:
        if _configured:
            privacy_logger.setLevel(_normalize_level(level))
            return privacy_logger

        normalized_level = _normalize_level(level)

        privacy_logger.setLevel(normalized_level)
        privacy_logger.propagate = False

        # Remove handlers that may have been added during an earlier
        # partial initialization.
        for handler in list(privacy_logger.handlers):
            privacy_logger.removeHandler(handler)
            handler.close()

        if not enabled:
            privacy_logger.addHandler(logging.NullHandler())
            _configured = True
            return privacy_logger

        if max_bytes <= 0:
            raise ValueError("max_bytes must be greater than zero.")

        if backup_count < 0:
            raise ValueError("backup_count cannot be negative.")

        formatter = logging.Formatter(
            fmt=DEFAULT_LOG_FORMAT,
            datefmt=DEFAULT_DATE_FORMAT,
        )

        resolved_log_path = (
            Path(log_path).expanduser().resolve()
            if log_path is not None
            else get_log_path()
        )

        ensure_runtime_directories()
        resolved_log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        file_handler = logging.handlers.RotatingFileHandler(
            filename=resolved_log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
            delay=True,
        )
        file_handler.setLevel(normalized_level)
        file_handler.setFormatter(formatter)

        privacy_logger.addHandler(file_handler)

        # pythonw.exe and windowed builds have no console: sys.stdout is
        # None there.
        if console and sys.stdout is not None:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(normalized_level)
            console_handler.setFormatter(formatter)

            privacy_logger.addHandler(console_handler)

        _configured = True

    privacy_logger.info(
        "Logging initialized. Log file: %s",
        resolved_log_path,
    )

    return privacy_logger


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger inside the Privacy Guard namespace.

    Examples:
        get_logger("monitoring")
        get_logger(__name__)
    """
    if name == "privacy_guard":
        return logging.getLogger(name)

    if name.startswith("privacy_guard."):
        return logging.getLogger(name)

    return logging.getLogger(f"privacy_guard.{name}")


def install_exception_hooks() -> None:
    """
    Log uncaught exceptions from the main and background threads.
    """
    logger = get_logger("exceptions")

    original_system_hook = sys.excepthook
    original_thread_hook = threading.excepthook

    def system_exception_hook(
        exception_type: Type[BaseException],
        exception: BaseException,
        traceback: TracebackType | None,
    ) -> None:
        if issubclass(exception_type, KeyboardInterrupt):
            original_system_hook(
                exception_type,
                exception,
                traceback,
            )
            return

        logger.critical(
            "Unhandled application exception.",
            exc_info=(
                exception_type,
                exception,
                traceback,
            ),
        )

    def thread_exception_hook(
        arguments: threading.ExceptHookArgs,
    ) -> None:
        if arguments.exc_type is SystemExit:
            return

        logger.critical(
            "Unhandled exception in thread '%s'.",
            arguments.thread.name
            if arguments.thread is not None
            else "unknown",
            exc_info=(
                arguments.exc_type,
                arguments.exc_value,
                arguments.exc_traceback,
            ),
        )

        original_thread_hook(arguments)

    sys.excepthook = system_exception_hook
    threading.excepthook = thread_exception_hook


def set_log_level(level: int | str) -> None:
    """
    Change the current logging level for all Privacy Guard handlers.
    """
    normalized_level = _normalize_level(level)
    privacy_logger = logging.getLogger("privacy_guard")

    privacy_logger.setLevel(normalized_level)

    for handler in privacy_logger.handlers:
        handler.setLevel(normalized_level)


def shutdown_logging() -> None:
    """
    Flush and close all Privacy Guard log handlers.
    """
    global _configured

    with _configuration_lock:
        privacy_logger = logging.getLogger("privacy_guard")

        for handler in list(privacy_logger.handlers):
            try:
                handler.flush()
                handler.close()
            finally:
                privacy_logger.removeHandler(handler)

        _configured = False


def _normalize_level(level: int | str) -> int:
    if isinstance(level, int):
        return level

    if isinstance(level, str):
        normalized_name = level.strip().upper()
        normalized_level = logging.getLevelName(normalized_name)

        if isinstance(normalized_level, int):
            return normalized_level

    raise ValueError(
        f"Invalid logging level: {level!r}"
    )
