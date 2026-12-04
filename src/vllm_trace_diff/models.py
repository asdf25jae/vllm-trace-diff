"""Core intermediate representation (IR) dataclasses for trace summaries and diffs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class HwMetricStats:
    """Summary percentiles for a single nsys GPU_METRICS counter."""

    p50: float
    p95: float
    mean: float
    samples: int


@dataclass(frozen=True)
class CategoryBreakdown:
    """Aggregated GPU stream time and call count for one LLM kernel category."""

    category: str
    total_ms: float
    count: int


@dataclass(frozen=True)
class BubbleStats:
    """GPU busy/idle summary derived from sweep-line merged intervals."""

    gpu_busy_ms: float
    gpu_idle_ms: float
    gpu_busy_pct: float
    gpu_idle_pct: float
    total_gaps: int
    sig_gaps_20us: int
    p95_gap_us: float
    max_gap_ms: float
    sync_overlap_idle_ms: float = 0.0


@dataclass
class TraceSummary:
    """Normalized per-trace analysis result produced from an nsys SQLite file."""

    path: str
    gpu_name: str
    nvtx_range: str
    window_ms: float
    bubbles: BubbleStats
    kernel_count: int
    graph_replays: int
    launch_calls: int
    graph_launch_calls: int
    memcpy_mb: float
    categories: dict[str, CategoryBreakdown] = field(default_factory=dict)
    hw_metrics: dict[str, HwMetricStats] = field(default_factory=dict)
    diagnoses: list[str] = field(default_factory=list)


@dataclass
class TraceDiff:
    """Structured comparison between a baseline and candidate TraceSummary."""

    base: TraceSummary
    head: TraceSummary
    wall_speedup: float
    wall_delta_pct: float
    busy_delta_pp: float
    idle_delta_pp: float
    summary_notes: list[str] = field(default_factory=list)
