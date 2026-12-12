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

    Example:
        >>> from vllm_trace_diff.models import BubbleStats, TraceSummary
        >>> base = TraceSummary(
        ...     path="eager.sqlite", gpu_name="A100", nvtx_range="vllm", window_ms=2000.0,
        ...     bubbles=BubbleStats(1000.0, 1000.0, 50.0, 50.0, 1000, 500, 100.0, 5.0, 1.0),
        ...     kernel_count=10000, graph_replays=0, launch_calls=10000, graph_launch_calls=0,
        ...     memcpy_mb=0.1,
        ... )
        >>> head = TraceSummary(
        ...     path="graph.sqlite", gpu_name="A100", nvtx_range="vllm", window_ms=1000.0,
        ...     bubbles=BubbleStats(990.0, 10.0, 99.0, 1.0, 10, 1, 5.0, 1.0, 1.0),
        ...     kernel_count=200, graph_replays=100, launch_calls=200, graph_launch_calls=100,
        ...     memcpy_mb=0.1,
        ... )
        >>> d = diff_traces(base, head)
        >>> (round(d.wall_speedup, 2), round(d.wall_delta_pct, 1), round(d.idle_delta_pp, 1))
        (2.0, -50.0, -49.0)
    """
    if base.window_ms > 0.0 and head.window_ms > 0.0:
        wall_speedup = base.window_ms / head.window_ms
        wall_delta_pct = ((head.window_ms - base.window_ms) / base.window_ms) * 100.0
    elif base.window_ms == 0.0 and head.window_ms == 0.0:
        wall_speedup = 1.0
        wall_delta_pct = 0.0
    else:
        wall_speedup = 0.0
        wall_delta_pct = 0.0

    busy_delta_pp = head.bubbles.gpu_busy_pct - base.bubbles.gpu_busy_pct
    idle_delta_pp = head.bubbles.gpu_idle_pct - base.bubbles.gpu_idle_pct

    notes: list[str] = []

    # 1. Wall-clock speedup or regression
    if abs(wall_delta_pct) >= 2.0 and wall_speedup > 0.0:
        if wall_delta_pct < 0.0:
            notes.append(
                f"Wall time improved {wall_delta_pct:+.1f}% ({wall_speedup:.2f}x faster: "
                f"{base.window_ms:.1f} ms -> {head.window_ms:.1f} ms)"
            )
        else:
            slowdown = 1.0 / wall_speedup
            notes.append(
                f"Wall time regressed {wall_delta_pct:+.1f}% ({slowdown:.2f}x slower: "
                f"{base.window_ms:.1f} ms -> {head.window_ms:.1f} ms)"
            )

    # 2. GPU idle bubble shift
    if abs(idle_delta_pp) >= 1.0:
        direction = "reduced" if idle_delta_pp < 0.0 else "regressed"
        notes.append(
            f"GPU idle bubbles {direction} by {idle_delta_pp:+.1f} pp "
            f"({base.bubbles.gpu_idle_pct:.1f}% -> {head.bubbles.gpu_idle_pct:.1f}%)"
        )

    # 3. Kernel launch & CUDA Graph replay shift
    graph_toggled = (base.graph_replays == 0) != (head.graph_replays == 0)
    launch_delta_pct = (
        ((head.launch_calls - base.launch_calls) / base.launch_calls) * 100.0
        if base.launch_calls > 0
        else 0.0
    )
    if graph_toggled or abs(launch_delta_pct) >= 20.0:
        notes.append(
            f"CUDA kernel launches shifted {launch_delta_pct:+.1f}% "
            f"({base.launch_calls:,} -> {head.launch_calls:,}); "
            f"CUDA Graph replays {base.graph_replays:,} -> {head.graph_replays:,}"
        )

    # 4. Host-device sync overlapping GPU idle time
    base_sync_pct = (
        (base.bubbles.sync_overlap_idle_ms / base.window_ms) * 100.0
        if base.window_ms > 0.0
        else 0.0
    )
    head_sync_pct = (
        (head.bubbles.sync_overlap_idle_ms / head.window_ms) * 100.0
        if head.window_ms > 0.0
        else 0.0
    )
    sync_delta_pp = head_sync_pct - base_sync_pct
    if abs(sync_delta_pp) >= 2.0:
        notes.append(
            f"Sync overlapping GPU idle shifted {sync_delta_pp:+.1f} pp "
            f"({base_sync_pct:.1f}% -> {head_sync_pct:.1f}%)"
        )

    # 5. Hardware counter p50 shifts (Tensor Active & HBM DRAM Read BW)
    for key, label in (
        ("tensor_active", "Tensor Active p50"),
        ("dram_read", "HBM DRAM Read BW p50"),
    ):
        bm = base.hw_metrics.get(key)
        hm = head.hw_metrics.get(key)
        if bm is not None and hm is not None:
            delta_pp = hm.p50 - bm.p50
            if abs(delta_pp) >= 10.0:
                notes.append(f"{label} shifted {delta_pp:+.1f} pp ({bm.p50:.1f}% -> {hm.p50:.1f}%)")

    # 6. Memcpy volume shift
    memcpy_delta_mb = head.memcpy_mb - base.memcpy_mb
    if abs(memcpy_delta_mb) >= 10.0:
        notes.append(
            f"Memcpy volume shifted {memcpy_delta_mb:+.1f} MB "
            f"({base.memcpy_mb:.1f} MB -> {head.memcpy_mb:.1f} MB)"
        )

    # 7. Largest category GPU stream-time mover
    all_cats = set(base.categories) | set(head.categories)
    if all_cats:
        top_cat = max(
            all_cats,
            key=lambda c: abs(
                (head.categories[c].total_ms if c in head.categories else 0.0)
                - (base.categories[c].total_ms if c in base.categories else 0.0)
            ),
        )
        base_ms = base.categories[top_cat].total_ms if top_cat in base.categories else 0.0
        head_ms = head.categories[top_cat].total_ms if top_cat in head.categories else 0.0
        cat_delta_ms = head_ms - base_ms
        if abs(cat_delta_ms) >= 5.0:
            notes.append(
                f"Largest category shift: {top_cat} "
                f"({base_ms:.1f} ms -> {head_ms:.1f} ms, {cat_delta_ms:+.1f} ms)"
            )

    if not notes:
        notes.append("No significant performance deltas detected between baseline and candidate")

    return TraceDiff(
        base=base,
        head=head,
        wall_speedup=wall_speedup,
        wall_delta_pct=wall_delta_pct,
        busy_delta_pp=busy_delta_pp,
        idle_delta_pp=idle_delta_pp,
        summary_notes=notes,
    )
