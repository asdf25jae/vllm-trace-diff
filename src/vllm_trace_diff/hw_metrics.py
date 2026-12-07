"""Dynamic TARGET_INFO_GPU_METRICS lookup and percentile aggregation."""

from __future__ import annotations

import sqlite3

from vllm_trace_diff.models import HwMetricStats

TARGET_HW_METRICS: dict[str, str] = {
    "sm_active": "SMs Active [Throughput %]",
    "tensor_active": "Tensor Active [Throughput %]",
    "dram_read": "DRAM Read Bandwidth [Throughput %]",
    "dram_write": "DRAM Write Bandwidth [Throughput %]",
    "pcie_rx": "PCIe RX Throughput [GB/s]",
    "pcie_tx": "PCIe TX Throughput [GB/s]",
}


def resolve_metric_ids(
    conn: sqlite3.Connection,
    tables: set[str] | None = None,
) -> dict[str, list[tuple[int, int]]]:
    """Map canonical metric keys to ``(typeId, metricId)`` pairs via ``TARGET_INFO_GPU_METRICS``.

    ``nsys`` documents that numeric ``metricId`` values are not stable across GPU models or
    driver versions, so we always resolve them dynamically by ``metricName``. Degrades cleanly
    to an empty dict when a trace was captured without ``--gpu-metrics-devices=all``.
    """
    if tables is None:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    if "TARGET_INFO_GPU_METRICS" not in tables:
        return {}

    rows = conn.execute(
        "SELECT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS"
    ).fetchall()
    if not rows:
        return {}

    resolved: dict[str, list[tuple[int, int]]] = {}
    for key, target_name in TARGET_HW_METRICS.items():
        target_lower = target_name.lower()
        exact = [
            (int(type_id), int(metric_id))
            for type_id, metric_id, name in rows
            if name and name.strip().lower() == target_lower
        ]
        if exact:
            resolved[key] = exact
            continue

        # Fallback: substring match on the metric stem + unit suffix when present.
        stem, _, suffix = target_lower.partition("[")
        stem = stem.strip()
        unit_tag = f"[{suffix}" if suffix else ""
        partial = [
            (int(type_id), int(metric_id))
            for type_id, metric_id, name in rows
            if name
            and stem in name.lower()
            and (not unit_tag or unit_tag in name.lower())
        ]
        if partial:
            resolved[key] = partial

    return resolved


def load_hw_metrics(conn: sqlite3.Connection, t0: int, t1: int) -> dict[str, HwMetricStats]:
    """Resolve metricIds by metricName and compute p50/p95/mean within [t0, t1].

    TODO (Milestone 3): Query GPU_METRICS using resolve_metric_ids(conn) and compute
    p50/p95/mean percentiles, degrading cleanly when GPU_METRICS is absent.
    """
    raise NotImplementedError("HW metrics aggregation will be implemented in Milestone 3.")
