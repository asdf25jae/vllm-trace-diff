"""Dynamic TARGET_INFO_GPU_METRICS lookup and percentile aggregation."""

from __future__ import annotations

import sqlite3

from vllm_trace_diff.models import HwMetricStats

TARGET_HW_METRICS: dict[str, str] = {
    "sm_active": "SMs Active [Throughput %]",
    "tensor_active": "Tensor Active [Throughput %]",
    "dram_read": "DRAM Read Bandwidth [Throughput %]",
    "dram_write": "DRAM Write Bandwidth [Throughput %]",
}


def load_hw_metrics(conn: sqlite3.Connection, t0: int, t1: int) -> dict[str, HwMetricStats]:
    """Resolve metricIds by metricName and compute p50/p95/mean within [t0, t1].

    TODO (Milestone 3): Query TARGET_INFO_GPU_METRICS + GPU_METRICS and degrade cleanly
    when a trace was captured without --gpu-metrics-devices=all.
    """
    raise NotImplementedError("HW metrics aggregation will be implemented in Milestone 3.")
