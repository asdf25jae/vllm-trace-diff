"""Sweep-line interval merging, idle-gap extraction, and overlap attribution."""

from __future__ import annotations

Interval = tuple[int, int]


def clip_intervals(intervals: list[Interval], t0: int, t1: int) -> list[Interval]:
    """Clip [start, end] intervals to [t0, t1], dropping empty or out-of-window spans."""
    clipped: list[Interval] = []
    for start, end in intervals:
        cs = max(start, t0)
        ce = min(end, t1)
        if ce > cs:
            clipped.append((cs, ce))
    return clipped


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    """Merge overlapping or adjacent [start, end] intervals in O(N log N)."""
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
    """Return idle [start, end] intervals within [t0, t1] given sorted merged busy intervals."""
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
    """Compute total nanosecond overlap between two lists of intervals (merges both first)."""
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
