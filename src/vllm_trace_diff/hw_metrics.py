"""Dynamic TARGET_INFO_GPU_METRICS lookup and percentile aggregation."""

from __future__ import annotations

import sqlite3
from collections import defaultdict

from vllm_trace_diff.intervals import percentile
from vllm_trace_diff.models import HwMetricStats

TARGET_HW_METRICS: dict[str, str] = {
    "sm_active": "SMs Active [Throughput %]",
    "tensor_active": "Tensor Active [Throughput %]",
    "dram_read": "DRAM Read Bandwidth [Throughput %]",
    "dram_write": "DRAM Write Bandwidth [Throughput %]",
    "pcie_rx": "PCIe RX Throughput [Throughput %]",
    "pcie_tx": "PCIe TX Throughput [Throughput %]",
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


def load_hw_metrics(
    conn: sqlite3.Connection,
    t0: int,
    t1: int,
    tables: set[str] | None = None,
) -> dict[str, HwMetricStats]:
    """Resolve metricIds by metricName and compute p50/p95/mean within ``[t0, t1]``.

    Degrades cleanly to ``{}`` when a trace was captured without ``--gpu-metrics-devices=all``
    (or when no hardware counter samples fall inside ``[t0, t1]``).
    """
    if tables is None:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    if "GPU_METRICS" not in tables or "TARGET_INFO_GPU_METRICS" not in tables:
        return {}

    resolved = resolve_metric_ids(conn, tables)
    if not resolved:
        return {}

    pair_to_key: dict[tuple[int, int], str] = {}
    metric_ids: set[int] = set()
    for key, pairs in resolved.items():
        for type_id, metric_id in pairs:
            pair_to_key[(type_id, metric_id)] = key
            metric_ids.add(metric_id)

    placeholders = ", ".join("?" for _ in metric_ids)
    sorted_ids = sorted(metric_ids)
    rows = conn.execute(
        f"""
        SELECT typeId, metricId, value
        FROM GPU_METRICS
        WHERE timestamp >= ? AND timestamp <= ?
          AND metricId IN ({placeholders})
        """,
        (t0, t1, *sorted_ids),
    ).fetchall()

    samples_by_key: dict[str, list[float]] = defaultdict(list)
    for type_id, metric_id, value in rows:
        if value is None:
            continue
        key = pair_to_key.get((int(type_id), int(metric_id)))
        if key is not None:
            samples_by_key[key].append(float(value))

    stats: dict[str, HwMetricStats] = {}
    for key in TARGET_HW_METRICS:
        values = samples_by_key.get(key)
        if not values:
            continue
        values.sort()
        stats[key] = HwMetricStats(
            p50=percentile(values, 50.0),
            p95=percentile(values, 95.0),
            mean=sum(values) / len(values),
            samples=len(values),
        )
    return stats
