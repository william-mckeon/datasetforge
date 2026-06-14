"""
DatasetForge Progress Tracking Module

This module provides progress tracking and checkpointing functionality
for resumable builds. It tracks bytes written, rows processed, and
timing information for each dataset.

Features:
    - Per-dataset progress tracking
    - Overall build progress
    - Checkpoint intervals for state saving
    - ETA calculation
    - Speed monitoring

Usage:
    from datasetforge.progress import ProgressTracker, DatasetProgress
    
    tracker = ProgressTracker(total_bytes=1000000000)
    tracker.update(bytes_written=50000000)
    print(tracker.eta_seconds)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional
from datetime import datetime, timezone

from datasetforge.logger import get_logger, format_size, format_duration

logger = get_logger(__name__)


@dataclass
class DatasetProgress:
    """Progress tracking for a single dataset."""
    identifier: str
    target_bytes: int = 0
    written_bytes: int = 0
    rows_processed: int = 0
    status: str = "pending"  # pending, in_progress, completed, failed
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    
    @property
    def progress_percent(self) -> float:
        if self.target_bytes == 0:
            return 0.0
        return (self.written_bytes / self.target_bytes) * 100
    
    @property
    def is_complete(self) -> bool:
        return self.status == "completed"
    
    @property
    def is_failed(self) -> bool:
        return self.status == "failed"
    
    def start(self) -> None:
        self.status = "in_progress"
        self.started_at = datetime.now(timezone.utc).isoformat()
    
    def complete(self) -> None:
        self.status = "completed"
        self.completed_at = datetime.now(timezone.utc).isoformat()
    
    def fail(self, error: str) -> None:
        self.status = "failed"
        self.error = error
        self.completed_at = datetime.now(timezone.utc).isoformat()


class ProgressTracker:
    """
    Tracks overall build progress and manages checkpointing.
    
    This class monitors bytes written, calculates speed and ETA,
    and determines when to save checkpoint state.
    """
    
    def __init__(
        self,
        total_bytes: int,
        log_interval: int = 60,
        checkpoint_interval: int = 100 * 1024 * 1024,  # 100MB
        rich_enabled: bool = True,
    ):
        self.total_bytes = total_bytes
        self.log_interval = log_interval
        self.checkpoint_interval = checkpoint_interval
        self.rich_enabled = rich_enabled
        
        self.written_bytes = 0
        self.start_time = time.time()
        self._last_log_time = self.start_time
        self._last_checkpoint_bytes = 0
        self._last_update_time = self.start_time
        self._last_update_bytes = 0
        
        self._speed_window: list[tuple[float, int]] = []
        self._speed_window_size = 10
    
    @property
    def elapsed_seconds(self) -> float:
        return time.time() - self.start_time
    
    @property
    def progress_percent(self) -> float:
        if self.total_bytes == 0:
            return 0.0
        return (self.written_bytes / self.total_bytes) * 100
    
    @property
    def bytes_per_second(self) -> float:
        if not self._speed_window:
            elapsed = self.elapsed_seconds
            if elapsed == 0:
                return 0.0
            return self.written_bytes / elapsed
        
        if len(self._speed_window) < 2:
            return 0.0
        
        oldest = self._speed_window[0]
        newest = self._speed_window[-1]
        
        time_delta = newest[0] - oldest[0]
        bytes_delta = newest[1] - oldest[1]
        
        if time_delta == 0:
            return 0.0
        
        return bytes_delta / time_delta
    
    @property
    def eta_seconds(self) -> Optional[float]:
        speed = self.bytes_per_second
        if speed <= 0:
            return None
        remaining_bytes = self.total_bytes - self.written_bytes
        return remaining_bytes / speed
    
    @property
    def eta_formatted(self) -> str:
        eta = self.eta_seconds
        if eta is None:
            return "calculating..."
        return format_duration(eta)
    
    def update(self, bytes_written: int) -> None:
        """Update progress with newly written bytes."""
        now = time.time()
        
        self.written_bytes = bytes_written
        
        self._speed_window.append((now, bytes_written))
        if len(self._speed_window) > self._speed_window_size:
            self._speed_window.pop(0)
        
        self._last_update_time = now
        self._last_update_bytes = bytes_written
        
        if now - self._last_log_time >= self.log_interval:
            self._log_progress()
            self._last_log_time = now
    
    def should_checkpoint(self) -> bool:
        """Check if a checkpoint should be saved."""
        bytes_since_checkpoint = self.written_bytes - self._last_checkpoint_bytes
        
        if bytes_since_checkpoint >= self.checkpoint_interval:
            self._last_checkpoint_bytes = self.written_bytes
            return True
        
        return False
    
    def _log_progress(self) -> None:
        """Log current progress."""
        speed = self.bytes_per_second
        speed_str = f"{format_size(int(speed))}/s" if speed > 0 else "calculating..."
        
        logger.info(
            f"Progress: {format_size(self.written_bytes)} / {format_size(self.total_bytes)} "
            f"({self.progress_percent:.1f}%) | "
            f"Speed: {speed_str} | "
            f"ETA: {self.eta_formatted}"
        )
    
    def get_summary(self) -> dict:
        """Get a summary of current progress."""
        return {
            "total_bytes": self.total_bytes,
            "written_bytes": self.written_bytes,
            "progress_percent": self.progress_percent,
            "elapsed_seconds": self.elapsed_seconds,
            "bytes_per_second": self.bytes_per_second,
            "eta_seconds": self.eta_seconds,
        }
    
    def reset(self) -> None:
        """Reset the tracker for a new build."""
        self.written_bytes = 0
        self.start_time = time.time()
        self._last_log_time = self.start_time
        self._last_checkpoint_bytes = 0
        self._last_update_time = self.start_time
        self._last_update_bytes = 0
        self._speed_window.clear()