"""Read-only SQLite trace loader, .nsys-rep auto-export, and NVTX windowing."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

from vllm_trace_diff.models import TraceSummary


def ensure_sqlite_path(trace_path: Path) -> Path:
    """Return a readable .sqlite path, auto-exporting .nsys-rep when nsys is on PATH."""
    if trace_path.suffix == ".sqlite":
        return trace_path
    if trace_path.suffix == ".nsys-rep":
        nsys_bin = shutil.which("nsys")
        if not nsys_bin:
            raise RuntimeError(
                f"Received {trace_path.name} but `nsys` is not on PATH. "
                "Export it first with: nsys export --type sqlite <file>.nsys-rep"
            )
        out_path = Path(tempfile.gettempdir()) / f"{trace_path.stem}.sqlite"
        subprocess.run(
            [
                nsys_bin,
                "export",
                "--type",
                "sqlite",
                "--force-overwrite",
                "true",
                "-o",
                str(out_path),
                str(trace_path),
            ],
            check=True,
        )
        return out_path
    raise ValueError(
        f"Unsupported trace file extension: {trace_path.suffix} (expected .sqlite or .nsys-rep)"
    )


def open_readonly_sqlite(sqlite_path: Path) -> sqlite3.Connection:
    """Open an nsys SQLite database in read-only URI mode."""
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Trace file not found: {sqlite_path}")
    return sqlite3.connect(f"file:{sqlite_path.resolve()}?mode=ro", uri=True)


def load_trace_summary(trace_path: Path, nvtx_pattern: str | None = None) -> TraceSummary:
    """Parse an nsys .sqlite (or .nsys-rep) trace into a normalized TraceSummary.

    TODO (Milestone 1-3):
      1. Resolve NVTX_EVENTS window matching `nvtx_pattern` (fallback to full GPU span).
      2. Query CUPTI_ACTIVITY_KIND_KERNEL, GRAPH_TRACE, MEMCPY, RUNTIME, SYNCHRONIZATION.
      3. Merge intervals per deviceId, compute idle gaps, and intersect sync events with idle gaps.
      4. Aggregate TARGET_INFO_GPU_METRICS / GPU_METRICS percentiles and attach diagnostics.
    """
    raise NotImplementedError("SQLite trace loading will be implemented in Milestone 1.")
