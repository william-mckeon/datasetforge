"""
DatasetForge Logging Module

This module provides centralized logging configuration for DatasetForge.
It supports both console and file logging with optional rich formatting
for progress bars and colored output.

Features:
    - Structured logging with timestamps
    - File logging with rotation
    - Rich console output with colors and progress bars
    - Configurable log levels
    - Thread-safe logging
    - Size and duration formatting utilities

Usage:
    from datasetforge.logger import setup_logging, get_logger
    
    # Set up logging once at startup
    setup_logging(level="INFO", log_file="/output/datasetforge.log")
    
    # Get logger for a module
    logger = get_logger(__name__)
    logger.info("Starting process...")
"""

from __future__ import annotations

import sys
import logging
from pathlib import Path
from typing import Optional

# Try to import rich for enhanced console output
try:
    from rich.logging import RichHandler
    from rich.console import Console
    from rich.progress import (
        Progress, SpinnerColumn, TextColumn, BarColumn,
        TaskProgressColumn, TimeRemainingColumn, TimeElapsedColumn,
        DownloadColumn,
    )
    from rich.table import Table
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# Module Constants
DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
RICH_FORMAT = "%(message)s"

# Global state
_loggers: dict[str, logging.Logger] = {}
_initialized = False
_console: Optional["Console"] = None


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    rich_enabled: bool = True,
    console_enabled: bool = True,
) -> None:
    """Configure logging for DatasetForge."""
    global _initialized, _console
    
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger("datasetforge")
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    
    if console_enabled:
        if rich_enabled and RICH_AVAILABLE:
            _console = Console(stderr=True)
            console_handler = RichHandler(
                console=_console, show_time=True, show_path=False,
                rich_tracebacks=True, tracebacks_show_locals=False,
            )
            console_handler.setFormatter(logging.Formatter(RICH_FORMAT))
        else:
            console_handler = logging.StreamHandler(sys.stderr)
            console_handler.setFormatter(
                logging.Formatter(DEFAULT_FORMAT, DEFAULT_DATE_FORMAT)
            )
        console_handler.setLevel(numeric_level)
        root_logger.addHandler(console_handler)
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter(DEFAULT_FORMAT, DEFAULT_DATE_FORMAT)
        )
        file_handler.setLevel(numeric_level)
        root_logger.addHandler(file_handler)
        root_logger.info(f"Logging initialized: {log_path}")
    
    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """Get a logger for a module."""
    global _initialized
    if not _initialized:
        setup_logging()
    if not name.startswith("datasetforge"):
        name = f"datasetforge.{name}"
    if name not in _loggers:
        _loggers[name] = logging.getLogger(name)
    return _loggers[name]


def get_console() -> Optional["Console"]:
    """Get the rich console instance if available."""
    return _console


def format_size(bytes_value: int) -> str:
    """Format a byte count as human-readable string."""
    if bytes_value is None:
        return "unknown"
    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if abs(bytes_value) < 1024:
            return f"{bytes_value:.1f} {unit}"
        bytes_value /= 1024
    return f"{bytes_value:.1f} EB"


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as human-readable string."""
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if seconds or not parts:
        parts.append(f"{seconds}s")
    return " ".join(parts)


def format_rate(bytes_per_second: float) -> str:
    """Format a byte rate as human-readable string."""
    if bytes_per_second is None or bytes_per_second <= 0:
        return "0 B/s"
    return f"{format_size(int(bytes_per_second))}/s"


def format_number(value: int) -> str:
    """Format a number with thousand separators."""
    return f"{value:,}"


class ProgressBar:
    """Progress bar wrapper for long-running operations."""
    
    def __init__(
        self,
        description: str,
        total: Optional[int] = None,
        unit: str = "items",
        rich_enabled: bool = True,
    ):
        self.description = description
        self.total = total
        self.unit = unit
        self.use_rich = rich_enabled and RICH_AVAILABLE
        self.completed = 0
        self._progress = None
        self._task_id = None
        self._logger = get_logger("progress")
        self._last_log_time = 0
        self._log_interval = 30
    
    def __enter__(self) -> "ProgressBar":
        if self.use_rich:
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(), TaskProgressColumn(),
                TextColumn("•"), TimeElapsedColumn(),
                TextColumn("•"), TimeRemainingColumn(),
                console=Console(stderr=True),
            )
            self._progress.__enter__()
            self._task_id = self._progress.add_task(self.description, total=self.total)
        else:
            self._logger.info(f"{self.description}: starting...")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.use_rich and self._progress:
            self._progress.__exit__(exc_type, exc_val, exc_tb)
        else:
            if exc_type is None:
                self._logger.info(
                    f"{self.description}: completed ({self.completed:,} {self.unit})"
                )
            else:
                self._logger.warning(
                    f"{self.description}: interrupted ({self.completed:,} {self.unit})"
                )
    
    def advance(self, amount: int = 1) -> None:
        self.completed += amount
        if self.use_rich and self._progress and self._task_id is not None:
            self._progress.advance(self._task_id, amount)
        else:
            import time
            now = time.time()
            if now - self._last_log_time >= self._log_interval:
                if self.total:
                    pct = (self.completed / self.total) * 100
                    self._logger.info(
                        f"{self.description}: {self.completed:,}/{self.total:,} ({pct:.1f}%)"
                    )
                else:
                    self._logger.info(f"{self.description}: {self.completed:,} {self.unit}")
                self._last_log_time = now
    
    def update(self, completed: int) -> None:
        advance_by = completed - self.completed
        if advance_by > 0:
            self.advance(advance_by)


class ByteProgressBar(ProgressBar):
    """Progress bar for byte-based operations."""
    
    def __init__(
        self,
        description: str,
        total_bytes: Optional[int] = None,
        rich_enabled: bool = True,
    ):
        super().__init__(description, total_bytes, "bytes", rich_enabled)
        self.total_bytes = total_bytes
    
    def __enter__(self) -> "ByteProgressBar":
        if self.use_rich:
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(), DownloadColumn(),
                TextColumn("•"), TimeElapsedColumn(),
                TextColumn("•"), TimeRemainingColumn(),
                console=Console(stderr=True),
            )
            self._progress.__enter__()
            self._task_id = self._progress.add_task(self.description, total=self.total_bytes)
        else:
            target = format_size(self.total_bytes) if self.total_bytes else "unknown"
            self._logger.info(f"{self.description}: starting... (target: {target})")
        return self


def log_separator(logger: logging.Logger, char: str = "=", length: int = 60) -> None:
    """Log a separator line."""
    logger.info(char * length)


def log_header(logger: logging.Logger, title: str, char: str = "=", length: int = 60) -> None:
    """Log a header with title."""
    logger.info(char * length)
    logger.info(f"  {title}")
    logger.info(char * length)


def log_dict(logger: logging.Logger, data: dict, prefix: str = "  ") -> None:
    """Log a dictionary as key-value pairs."""
    for key, value in data.items():
        if isinstance(value, int) and value > 1000:
            value = format_number(value)
        logger.info(f"{prefix}{key}: {value}")