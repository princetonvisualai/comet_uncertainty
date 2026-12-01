"""Format throughput, elapsed time, and completion estimates for long-running stages.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
import time
from typing import Any, Dict, Optional


class ProgressLogger:
    def __init__(self, stage: str, total_units: int, unit_name: str, enabled: bool = True):
        """Start timing a stage with a known unit type and optional total work count."""
        self.stage = str(stage)
        self.total_units = max(0, int(total_units))
        self.unit_name = str(unit_name)
        self.enabled = bool(enabled)
        self.start_time = time.monotonic()

    def start(self, **extra):
        """Log the stage's expected work and any caller-supplied context."""
        if not self.enabled:
            return
        logging.info(
            "[%s] start total=%s %s%s",
            self.stage,
            self._format_units(self.total_units),
            self.unit_name,
            format_extra(extra),
        )

    def update(self, current_units: int, **extra):
        """Log completed units, throughput, and estimated time remaining."""
        if not self.enabled:
            return
        logging.info("[%s] %s%s", self.stage, self.progress_text(current_units), format_extra(extra))

    def done(self, current_units: int, **extra):
        """Log the final unit count and elapsed time."""
        if not self.enabled:
            return
        logging.info("[%s] done %s%s", self.stage, self.progress_text(current_units, done=True), format_extra(extra))

    def progress_text(self, current_units: int, done: bool = False) -> str:
        """Format progress using the completed unit count and time since initialization."""
        current = max(0, int(current_units))
        total = max(0, int(self.total_units))
        elapsed = max(1e-9, time.monotonic() - self.start_time)
        rate = current / elapsed
        if total > 0 and current > 0:
            frac = min(1.0, current / total)
            eta = 0.0 if done else max(0.0, (total - current) / max(rate, 1e-9))
            progress = (
                f"{self._format_units(current)}/{self._format_units(total)} {self.unit_name} "
                f"({frac * 100:.1f}%)"
            )
        else:
            eta = None
            progress = f"{self._format_units(current)} {self.unit_name}"
        return (
            f"{progress} elapsed={format_duration(elapsed)} "
            f"rate={self._format_rate(rate)} eta={format_duration(eta)}"
        )

    def _format_units(self, value: int) -> str:
        """Format counts as bytes or integers according to the stage's unit type."""
        if self.unit_name == "bytes":
            return format_bytes(value)
        return format_int(value)

    def _format_rate(self, value: float) -> str:
        """Format throughput in the stage's units per second."""
        if self.unit_name == "bytes":
            return f"{format_bytes(value)}/s"
        return format_rate(value, self.unit_name)


class RowFileProgressLogger:
    def __init__(self, stage: str, total_bytes: int, total_rows: int = 0, enabled: bool = True):
        """Start timing a file scan with a byte size and optional target row count."""
        self.stage = str(stage)
        self.total_bytes = max(1, int(total_bytes))
        self.total_rows = max(0, int(total_rows))
        self.enabled = bool(enabled)
        self.start_time = time.monotonic()

    def start(self, **extra):
        """Log the beginning of a file scan and its row target when supplied."""
        if not self.enabled:
            return
        if self.total_rows > 0:
            extra = {"target_rows": self.total_rows, **extra}
        logging.info("[%s] start%s", self.stage, format_extra(extra))

    def update(self, bytes_read: int, rows: int, **extra):
        """Log the current row count and file-scan progress."""
        if not self.enabled:
            return
        logging.info("[%s] %s%s", self.stage, self.progress_text(bytes_read, rows), format_extra(extra))

    def done(self, bytes_read: int, rows: int, **extra):
        """Log the final row count and elapsed time for the file scan."""
        if not self.enabled:
            return
        logging.info("[%s] done %s%s", self.stage, self.progress_text(bytes_read, rows, done=True), format_extra(extra))

    def progress_text(self, bytes_read: int, rows: int, done: bool = False) -> str:
        """Estimate completion from the row target if known, otherwise from the fraction of bytes read."""
        elapsed = max(1e-9, time.monotonic() - self.start_time)
        row_rate = int(rows) / elapsed
        if self.total_rows > 0:
            frac = min(1.0, int(rows) / max(1, self.total_rows))
            eta = 0.0 if done else max(0.0, (self.total_rows - int(rows)) / max(row_rate, 1e-9))
            progress = f"rows={format_int(rows)}/{format_int(self.total_rows)} ({frac * 100:.1f}%)"
        else:
            frac = min(1.0, int(bytes_read) / max(1, self.total_bytes))
            byte_rate = int(bytes_read) / elapsed
            eta = 0.0 if done else max(0.0, (self.total_bytes - int(bytes_read)) / max(byte_rate, 1e-9))
            progress = f"rows={format_int(rows)} file={frac * 100:.1f}%"
        return (
            f"{progress} elapsed={format_duration(elapsed)} "
            f"rate={format_rate(row_rate, 'rows')} eta={format_duration(eta)}"
        )


def format_extra(extra: Dict[str, Any]) -> str:
    """Format nonmissing context fields as key-value pairs for a progress message."""
    items = [f"{key}={format_value(value)}" for key, value in extra.items() if value is not None]
    return "" if not items else " " + " ".join(items)


def format_value(value: Any) -> str:
    """Render a progress field while preserving boolean labels and formatting integer counts."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return format_int(value)
    return str(value)


def format_duration(seconds: Optional[float]) -> str:
    """Format seconds as a clock duration, or report an unknown estimate."""
    if seconds is None:
        return "unknown"
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_rate(value: float, unit_name: str) -> str:
    """Format the processing rate with its unit name and magnitude-dependent precision."""
    value = float(value)
    if abs(value) >= 100.0:
        return f"{value:,.0f} {unit_name}/s"
    if abs(value) >= 10.0:
        return f"{value:,.1f} {unit_name}/s"
    return f"{value:,.2f} {unit_name}/s"


def format_int(value: int) -> str:
    """Format an integer count with thousands separators."""
    return f"{int(value):,}"


def format_bytes(value: float) -> str:
    """Scale a byte count to a human-readable binary unit."""
    value = float(value)
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    for unit in units:
        if abs(value) < 1024.0 or unit == units[-1]:
            if unit == "B":
                return str(int(value))
            return f"{value:.1f}{unit}"
        value /= 1024.0
