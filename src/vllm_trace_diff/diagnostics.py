"""Rule-based bottleneck diagnostics and before/after trace diffing."""

from __future__ import annotations

from vllm_trace_diff.models import TraceDiff, TraceSummary


def diagnose_trace(summary: TraceSummary) -> list[str]:
    """Return human-readable bottleneck callouts for a single trace.

    TODO (Milestone 3): Implement CPU-launch bound, sync-stalled (idle-overlap only),
    compute-bound, HBM-bound, and NCCL comms-bound heuristics.
    """
    raise NotImplementedError("Bottleneck diagnostics will be implemented in Milestone 3.")


def diff_traces(base: TraceSummary, head: TraceSummary) -> TraceDiff:
    """Compute deltas and regression notes between a baseline and candidate trace.

    TODO (Milestone 4): Compute wall speedup, busy/idle pp deltas, and diff summary notes.
    """
    raise NotImplementedError("Trace diffing will be implemented in Milestone 4.")
