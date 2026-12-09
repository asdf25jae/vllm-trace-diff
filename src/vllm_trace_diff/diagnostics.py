"""Rule-based bottleneck diagnostics and before/after trace diffing."""

from __future__ import annotations

from vllm_trace_diff.classifier import COMMS_CATEGORY
from vllm_trace_diff.models import TraceDiff, TraceSummary

# Bottleneck heuristic thresholds (from docs/design.md).
CPU_LAUNCH_IDLE_PCT = 20.0
CPU_LAUNCH_RATE_PER_SEC = 5_000.0
SYNC_STALL_IDLE_PCT = 10.0
COMPUTE_TENSOR_P50_PCT = 65.0
COMPUTE_DRAM_MAX_P50_PCT = 40.0
HBM_DRAM_P50_PCT = 65.0
HBM_TENSOR_MAX_P50_PCT = 40.0
COMMS_TIME_PCT = 20.0


def diagnose_trace(summary: TraceSummary) -> list[str]:
    """Return human-readable bottleneck callouts for a single trace.

    Evaluates five LLM-serving bottleneck heuristics:
      - **CPU-Launch Bound:** ``gpu_idle_pct > 20%`` and ``launches_per_sec > 5,000``
      - **Sync-Stalled:** ``sync_overlap_idle_ms / window_ms > 10%``
      - **Compute-Bound (Prefill):** ``tensor_active.p50 > 65%`` and ``dram_read.p50 < 40%``
      - **HBM-Bound (Decode):** ``dram_read.p50 > 65%`` and ``tensor_active.p50 < 40%``
      - **Comms-Bound (Multi-GPU TP/EP):** ``Collective Comms > 20%`` of GPU stream time

    Example:
        >>> from vllm_trace_diff.models import BubbleStats, HwMetricStats, TraceSummary
        >>> s = TraceSummary(
        ...     path="decode.sqlite", gpu_name="A100", nvtx_range="vllm", window_ms=1000.0,
        ...     bubbles=BubbleStats(990.0, 10.0, 99.0, 1.0, 10, 1, 5.0, 1.0, 0.5),
        ...     kernel_count=100, graph_replays=100, launch_calls=100, graph_launch_calls=100,
        ...     memcpy_mb=0.1,
        ...     hw_metrics={
        ...         "tensor_active": HwMetricStats(26.0, 31.0, 25.0, 100),
        ...         "dram_read": HwMetricStats(80.0, 95.0, 78.0, 100),
        ...     },
        ... )
        >>> diagnose_trace(s)
        ['HBM bandwidth-bound (decode-like: DRAM Read BW p50=80.0%, Tensor Active p50=26.0%)']
    """
    notes: list[str] = []
    window_sec = summary.window_ms / 1000.0

    # 1. CPU-launch bound (eager mode / missing CUDA Graph coverage)
    if window_sec > 0.0:
        launches_per_sec = summary.launch_calls / window_sec
        if (
            summary.bubbles.gpu_idle_pct > CPU_LAUNCH_IDLE_PCT
            and launches_per_sec > CPU_LAUNCH_RATE_PER_SEC
        ):
            notes.append(
                f"CPU-launch bound ({summary.bubbles.gpu_idle_pct:.1f}% GPU idle, "
                f"{launches_per_sec:,.0f} kernel launches/s — check CUDA Graph coverage)"
            )

    # 2. Host-device sync stall overlapping GPU idle time (avoids async graph wait false positives)
    if summary.window_ms > 0.0:
        sync_idle_pct = (summary.bubbles.sync_overlap_idle_ms / summary.window_ms) * 100.0
        if sync_idle_pct > SYNC_STALL_IDLE_PCT:
            notes.append(
                f"Sync-stalled ({sync_idle_pct:.1f}% of window in host-device sync during "
                "GPU idle — check for blocking .item()/.cpu() calls)"
            )

    # 3 & 4. Hardware counter roofline regime (Compute-bound vs. HBM bandwidth-bound)
    tensor = summary.hw_metrics.get("tensor_active")
    dram_read = summary.hw_metrics.get("dram_read")
    if tensor is not None and dram_read is not None:
        if tensor.p50 > COMPUTE_TENSOR_P50_PCT and dram_read.p50 < COMPUTE_DRAM_MAX_P50_PCT:
            notes.append(
                f"Compute-bound (prefill-like: Tensor Active p50={tensor.p50:.1f}%, "
                f"DRAM Read BW p50={dram_read.p50:.1f}%)"
            )
        elif dram_read.p50 > HBM_DRAM_P50_PCT and tensor.p50 < HBM_TENSOR_MAX_P50_PCT:
            notes.append(
                f"HBM bandwidth-bound (decode-like: DRAM Read BW p50={dram_read.p50:.1f}%, "
                f"Tensor Active p50={tensor.p50:.1f}%)"
            )

    # 5. Multi-GPU collective communication bottleneck
    total_cat_ms = sum(cat.total_ms for cat in summary.categories.values())
    comms = summary.categories.get(COMMS_CATEGORY)
    if comms is not None and total_cat_ms > 0.0:
        comms_pct = (comms.total_ms / total_cat_ms) * 100.0
        if comms_pct > COMMS_TIME_PCT:
            notes.append(
                f"Comms-bound (Collective Comms = {comms_pct:.1f}% of GPU stream time — "
                "check TP/EP AllReduce overlap)"
            )

    if not notes:
        notes.append("Balanced / no single dominant bottleneck detected")

    return notes


def diff_traces(base: TraceSummary, head: TraceSummary) -> TraceDiff:
    """Compute deltas and regression notes between a baseline and candidate trace.

    TODO (Milestone 4): Compute wall speedup, busy/idle pp deltas, and diff summary notes.
    """
    raise NotImplementedError("Trace diffing will be implemented in Milestone 4.")
