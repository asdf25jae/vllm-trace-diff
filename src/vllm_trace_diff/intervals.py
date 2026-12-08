"""Sweep-line interval merging, idle-gap extraction, and overlap attribution."""

from __future__ import annotations

from collections.abc import Sequence

from vllm_trace_diff.models import BubbleStats

Interval = tuple[int, int]

DEFAULT_SIG_GAP_NS = 20_000  # 20 microseconds


def clip_intervals(intervals: list[Interval], t0: int, t1: int) -> list[Interval]:
    """Clip [start, end] intervals to [t0, t1], dropping empty or out-of-window spans.

    Example:
        >>> clip_intervals([(50, 120), (150, 250), (300, 400)], t0=100, t1=200)
        [(100, 120), (150, 200)]
    """
    clipped: list[Interval] = []
    for start, end in intervals:
        cs = max(start, t0)
        ce = min(end, t1)
        if ce > cs:
            clipped.append((cs, ce))
    return clipped


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    """Merge overlapping or adjacent [start, end] intervals in O(N log N).

    Example:
        >>> merge_intervals([(10, 50), (30, 70), (70, 80), (100, 120)])
        [(10, 80), (100, 120)]
    """
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def extract_idle_gaps(merged_busy: list[Interval], t0: int, t1: int) -> list[Interval]:
    """Return idle [start, end] intervals within [t0, t1] given sorted merged busy intervals.

    Example:
        >>> extract_idle_gaps([(10, 25), (40, 60)], t0=0, t1=100)
        [(0, 10), (25, 40), (60, 100)]
    """
    if t1 <= t0:
        return []
    if not merged_busy:
        return [(t0, t1)]

    gaps: list[Interval] = []
    if merged_busy[0][0] > t0:
        gaps.append((t0, merged_busy[0][0]))
    for idx in range(len(merged_busy) - 1):
        if merged_busy[idx + 1][0] > merged_busy[idx][1]:
            gaps.append((merged_busy[idx][1], merged_busy[idx + 1][0]))
    if merged_busy[-1][1] < t1:
        gaps.append((merged_busy[-1][1], t1))
    return gaps


def overlap_duration_ns(a: list[Interval], b: list[Interval]) -> int:
    """Compute total nanosecond overlap between two lists of intervals (merges both first).

    Example:
        >>> # GPU idle gap [500, 700] overlapped by host sync [450, 650] -> 150 ns
        >>> overlap_duration_ns([(500, 700)], [(450, 650)])
        150
    """
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    i = j = 0
    total = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            total += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def percentile(sorted_values: Sequence[int | float], pct: float) -> float:
    """Compute a linear-interpolated percentile over an already-sorted sequence.

    Uses ``rank = (pct / 100) * (len(sorted_values) - 1)`` and interpolates linearly
    between ``sorted_values[floor(rank)]`` and ``sorted_values[ceil(rank)]``.

    Example:
        >>> percentile([10, 20, 30, 40], 50.0)  # rank = 1.5 -> halfway between 20 and 30
        25.0
        >>> percentile([10, 20, 30, 40], 95.0)  # rank = 2.85 -> 30 + 0.85 * (40 - 30)
        38.5
    """
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    clamped = max(0.0, min(100.0, pct))
    rank = (clamped / 100.0) * (len(sorted_values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return float(sorted_values[lo]) + frac * (float(sorted_values[hi]) - float(sorted_values[lo]))


def _summarize_single_device(
    raw_intervals: list[Interval],
    t0: int,
    t1: int,
    sync_intervals: list[Interval],
    sig_gap_ns: int,
) -> tuple[BubbleStats, list[int]]:
    """Compute per-device BubbleStats and sorted idle gap durations (ns).

    Pipeline on one GPU within ``[t0, t1]``:
      1. Clip raw intervals to ``[t0, t1]`` and merge overlapping streams into busy spans.
      2. Extract idle gaps between merged busy spans and sort their nanosecond durations.
      3. Count total gaps, significant gaps (``> sig_gap_ns``), p95 (µs), and max gap (ms).
      4. Intersect ``sync_intervals`` with *idle gaps only* to measure true sync-stall ms.

    Example:
        >>> # 1 ms window: busy [0, 700us], idle gap [700us, 1000us] (300us > 20us),
        >>> # host sync [650us, 850us] overlaps 150us of the idle gap (ignoring 50us busy part).
        >>> stats, gaps = _summarize_single_device(
        ...     [(0, 700_000)], t0=0, t1=1_000_000, sync_intervals=[(650_000, 850_000)],
        ...     sig_gap_ns=20_000,
        ... )
        >>> (stats.gpu_busy_pct, stats.gpu_idle_pct, stats.sync_overlap_idle_ms, gaps)
        (70.0, 30.0, 0.15, [300000])
    """
    window_ns = max(t1 - t0, 0)
    if window_ns == 0:
        empty = BubbleStats(
            gpu_busy_ms=0.0,
            gpu_idle_ms=0.0,
            gpu_busy_pct=0.0,
            gpu_idle_pct=0.0,
            total_gaps=0,
            sig_gaps_20us=0,
            p95_gap_us=0.0,
            max_gap_ms=0.0,
            sync_overlap_idle_ms=0.0,
        )
        return empty, []

    merged_busy = merge_intervals(clip_intervals(raw_intervals, t0, t1))
    busy_ns = sum(end - start for start, end in merged_busy)
    idle_gaps = extract_idle_gaps(merged_busy, t0, t1)
    idle_ns = window_ns - busy_ns

    gap_durs_ns = sorted(end - start for start, end in idle_gaps)
    sig_gaps = sum(1 for dur in gap_durs_ns if dur > sig_gap_ns)
    p95_gap_us = percentile(gap_durs_ns, 95.0) / 1e3 if gap_durs_ns else 0.0
    max_gap_ms = gap_durs_ns[-1] / 1e6 if gap_durs_ns else 0.0

    clipped_syncs = clip_intervals(sync_intervals, t0, t1) if sync_intervals else []
    sync_overlap_ns = overlap_duration_ns(idle_gaps, clipped_syncs) if clipped_syncs else 0

    stats = BubbleStats(
        gpu_busy_ms=busy_ns / 1e6,
        gpu_idle_ms=idle_ns / 1e6,
        gpu_busy_pct=(busy_ns / window_ns) * 100.0,
        gpu_idle_pct=(idle_ns / window_ns) * 100.0,
        total_gaps=len(gap_durs_ns),
        sig_gaps_20us=sig_gaps,
        p95_gap_us=p95_gap_us,
        max_gap_ms=max_gap_ms,
        sync_overlap_idle_ms=sync_overlap_ns / 1e6,
    )
    return stats, gap_durs_ns


def compute_bubble_stats(
    device_intervals: dict[int, list[Interval]],
    t0: int,
    t1: int,
    sync_intervals: list[Interval] | None = None,
    *,
    sig_gap_ns: int = DEFAULT_SIG_GAP_NS,
) -> BubbleStats:
    """Compute merged-stream GPU busy/idle and sync-stall stats across one or more devices.

    For single-GPU traces, returns the exact per-device metrics. For multi-GPU traces,
    averages busy/idle/sync percentages and durations across active devices while aggregating
    gap counts and tail latencies across all devices. Note: ``sync_intervals`` are currently
    applied as host-wide sync spans (exact for single-GPU traces; per-device sync scoping is
    deferred for multi-GPU v0.2).

    Example:
        >>> # 2 GPUs in a 1 ms window: GPU 0 is 80% busy, GPU 1 is 40% busy -> 60% average busy.
        >>> stats = compute_bubble_stats(
        ...     {0: [(0, 800_000)], 1: [(0, 400_000)]}, t0=0, t1=1_000_000
        ... )
        >>> (stats.gpu_busy_pct, stats.gpu_idle_pct, stats.total_gaps, stats.max_gap_ms)
        (60.0, 40.0, 2, 0.6)
    """
    syncs = sync_intervals or []
    if not device_intervals:
        stats, _ = _summarize_single_device([], t0, t1, syncs, sig_gap_ns)
        return stats

    if len(device_intervals) == 1:
        only_intervals = next(iter(device_intervals.values()))
        stats, _ = _summarize_single_device(only_intervals, t0, t1, syncs, sig_gap_ns)
        return stats

    per_device: list[BubbleStats] = []
    all_gap_durs_ns: list[int] = []
    for dev_id in sorted(device_intervals):
        dev_stats, dev_gaps = _summarize_single_device(
            device_intervals[dev_id],
            t0,
            t1,
            syncs,
            sig_gap_ns,
        )
        per_device.append(dev_stats)
        all_gap_durs_ns.extend(dev_gaps)

    all_gap_durs_ns.sort()
    n_dev = len(per_device)
    return BubbleStats(
        gpu_busy_ms=sum(s.gpu_busy_ms for s in per_device) / n_dev,
        gpu_idle_ms=sum(s.gpu_idle_ms for s in per_device) / n_dev,
        gpu_busy_pct=sum(s.gpu_busy_pct for s in per_device) / n_dev,
        gpu_idle_pct=sum(s.gpu_idle_pct for s in per_device) / n_dev,
        total_gaps=sum(s.total_gaps for s in per_device),
        sig_gaps_20us=sum(s.sig_gaps_20us for s in per_device),
        p95_gap_us=percentile(all_gap_durs_ns, 95.0) / 1e3 if all_gap_durs_ns else 0.0,
        max_gap_ms=all_gap_durs_ns[-1] / 1e6 if all_gap_durs_ns else 0.0,
        sync_overlap_idle_ms=sum(s.sync_overlap_idle_ms for s in per_device) / n_dev,
    )
