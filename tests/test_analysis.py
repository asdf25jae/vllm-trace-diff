"""Unit tests for Milestone 3: taxonomy aggregation, HW metrics, diagnostics, and TraceSummary."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from vllm_trace_diff.classifier import (
    COMMS_CATEGORY,
    CUDA_GRAPH_CATEGORY,
    MEMCPY_CATEGORY,
    aggregate_categories,
    classify_kernel_names,
)
from vllm_trace_diff.diagnostics import diagnose_trace
from vllm_trace_diff.hw_metrics import load_hw_metrics
from vllm_trace_diff.loader import (
    GraphTraceEvent,
    KernelEvent,
    MemcpyEvent,
    load_trace_summary,
)
from vllm_trace_diff.models import BubbleStats, CategoryBreakdown, HwMetricStats, TraceSummary


def _make_summary(
    *,
    window_ms: float = 1000.0,
    gpu_idle_pct: float = 1.0,
    sync_overlap_idle_ms: float = 0.0,
    launch_calls: int = 100,
    categories: dict[str, CategoryBreakdown] | None = None,
    hw_metrics: dict[str, HwMetricStats] | None = None,
) -> TraceSummary:
    busy_pct = 100.0 - gpu_idle_pct
    return TraceSummary(
        path="synthetic.sqlite",
        gpu_name="NVIDIA A100-SXM4-40GB",
        nvtx_range="vllm_test",
        window_ms=window_ms,
        bubbles=BubbleStats(
            gpu_busy_ms=window_ms * busy_pct / 100.0,
            gpu_idle_ms=window_ms * gpu_idle_pct / 100.0,
            gpu_busy_pct=busy_pct,
            gpu_idle_pct=gpu_idle_pct,
            total_gaps=10,
            sig_gaps_20us=2,
            p95_gap_us=15.0,
            max_gap_ms=1.0,
            sync_overlap_idle_ms=sync_overlap_idle_ms,
        ),
        kernel_count=launch_calls,
        graph_replays=0,
        launch_calls=launch_calls,
        graph_launch_calls=0,
        memcpy_mb=0.0,
        categories=categories or {},
        hw_metrics=hw_metrics or {},
    )


def test_classify_kernel_names_falls_back_to_demangled() -> None:
    assert classify_kernel_names("kernel_entry", "void vllm::rotary_embedding_kernel()") == (
        "Norm / RoPE / Act"
    )
    assert classify_kernel_names("flash_fwd_kernel", "unrelated_name") == "Attention"
    assert classify_kernel_names("mystery_op", "still_mystery") == "Other Kernels"


def test_aggregate_categories_clips_sorts_and_deduplicates_graph_nodes() -> None:
    kernels = [
        # Straddles t0=100_000 -> clipped to [100_000, 300_000] = 0.2 ms
        KernelEvent(50_000, 300_000, 0, "ampere_bf16_gemm", "ampere_bf16_gemm", None),
        # Inside window -> 0.5 ms
        KernelEvent(300_000, 800_000, 0, "flash_fwd_splitkv", "flash_fwd_splitkv", None),
        # Completely outside window -> ignored
        KernelEvent(1_200_000, 1_500_000, 0, "ampere_bf16_gemm", "ampere_bf16_gemm", None),
    ]
    graphs = [GraphTraceEvent(800_000, 950_000, 0)]  # 0.15 ms
    memcpys = [MemcpyEvent(950_000, 1_000_000, 0, 2_500_000, "Host-to-Device")]  # 0.05 ms, 2.5 MB

    cats, memcpy_mb = aggregate_categories(kernels, graphs, memcpys, t0=100_000, t1=1_000_000)
    assert list(cats.keys()) == [
        "Attention",
        "GEMM / Linear",
        CUDA_GRAPH_CATEGORY,
        MEMCPY_CATEGORY,
    ]
    assert cats["Attention"].total_ms == pytest.approx(0.5)
    assert cats["GEMM / Linear"].total_ms == pytest.approx(0.2)
    assert cats[CUDA_GRAPH_CATEGORY].total_ms == pytest.approx(0.15)
    assert cats[MEMCPY_CATEGORY].total_ms == pytest.approx(0.05)
    assert memcpy_mb == pytest.approx(2.5)

    # Node-level graph kernels (graph_node_id > 0) skip enclosing GRAPH_TRACE on that device.
    node_kernels = [
        KernelEvent(100_000, 500_000, 0, "ampere_bf16_gemm", "ampere_bf16_gemm", graph_node_id=7)
    ]
    node_cats, _ = aggregate_categories(node_kernels, graphs, [], t0=100_000, t1=1_000_000)
    assert CUDA_GRAPH_CATEGORY not in node_cats
    assert node_cats["GEMM / Linear"].total_ms == pytest.approx(0.4)


def test_load_hw_metrics_percentiles_and_missing_table() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(
            """
            CREATE TABLE TARGET_INFO_GPU_METRICS (
                typeId INTEGER,
                metricId INTEGER,
                metricName TEXT
            );
            CREATE TABLE GPU_METRICS (
                timestamp INTEGER,
                typeId INTEGER,
                metricId INTEGER,
                value REAL
            );
            """
        )
        conn.executemany(
            "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?, ?)",
            [
                (10, 5, "Tensor Active [Throughput %]"),
                (10, 18, "DRAM Read Bandwidth [Throughput %]"),
            ],
        )
        # Samples inside [1000, 5000] plus out-of-window and wrong-typeId rows to ignore.
        conn.executemany(
            "INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)",
            [
                (500, 10, 5, 99.0),  # before t0 -> ignored
                (1000, 10, 5, 10.0),
                (2000, 10, 5, 20.0),
                (3000, 10, 5, 30.0),
                (4000, 10, 5, 40.0),
                (4500, 99, 5, 100.0),  # wrong typeId -> ignored
                (5000, 10, 5, None),  # NULL value -> ignored
                (2000, 10, 18, 80.0),
                (3000, 10, 18, 90.0),
            ],
        )

        metrics = load_hw_metrics(conn, t0=1000, t1=5000)
        assert set(metrics.keys()) == {"tensor_active", "dram_read"}
        assert metrics["tensor_active"].p50 == pytest.approx(25.0)
        assert metrics["tensor_active"].p95 == pytest.approx(38.5)
        assert metrics["tensor_active"].mean == pytest.approx(25.0)
        assert metrics["tensor_active"].samples == 4
        assert metrics["dram_read"].p50 == pytest.approx(85.0)
        assert metrics["dram_read"].samples == 2
    finally:
        conn.close()

    # Missing GPU_METRICS table degrades cleanly to {}.
    bare = sqlite3.connect(":memory:")
    try:
        assert load_hw_metrics(bare, 0, 10_000) == {}
    finally:
        bare.close()


def test_diagnose_trace_all_heuristics() -> None:
    # 1. CPU-launch bound (50% idle, 15,000 launches/s)
    cpu_notes = diagnose_trace(
        _make_summary(window_ms=1000.0, gpu_idle_pct=50.0, launch_calls=15000)
    )
    assert any("CPU-launch bound" in n for n in cpu_notes)

    # 2. Sync-stalled (15% of window in sync overlapping GPU idle)
    sync_notes = diagnose_trace(
        _make_summary(window_ms=1000.0, gpu_idle_pct=20.0, sync_overlap_idle_ms=150.0)
    )
    assert any("Sync-stalled" in n for n in sync_notes)

    # 3. Compute-bound (prefill-like)
    compute_notes = diagnose_trace(
        _make_summary(
            hw_metrics={
                "tensor_active": HwMetricStats(75.0, 88.0, 72.0, 100),
                "dram_read": HwMetricStats(22.0, 35.0, 21.0, 100),
            }
        )
    )
    assert any("Compute-bound" in n for n in compute_notes)

    # 4. HBM bandwidth-bound (decode-like)
    hbm_notes = diagnose_trace(
        _make_summary(
            hw_metrics={
                "tensor_active": HwMetricStats(26.0, 31.0, 25.0, 100),
                "dram_read": HwMetricStats(80.0, 95.0, 78.0, 100),
            }
        )
    )
    assert any("HBM bandwidth-bound" in n for n in hbm_notes)

    # 5. Comms-bound (Collective Comms > 20% of GPU stream time)
    comms_notes = diagnose_trace(
        _make_summary(
            categories={
                "GEMM / Linear": CategoryBreakdown("GEMM / Linear", 70.0, 10),
                COMMS_CATEGORY: CategoryBreakdown(COMMS_CATEGORY, 30.0, 10),
            }
        )
    )
    assert any("Comms-bound" in n for n in comms_notes)

    # 6. Healthy balanced fallback (no flags fired)
    balanced_notes = diagnose_trace(_make_summary())
    assert balanced_notes == ["Balanced / no single dominant bottleneck detected"]


def test_load_trace_summary_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "decode.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, deviceId INTEGER,
            shortName INTEGER, demangledName INTEGER, graphNodeId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (
            start INTEGER, end INTEGER, deviceId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INTEGER, end INTEGER, deviceId INTEGER, bytes INTEGER, copyKind INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INTEGER, end INTEGER);
        CREATE TABLE TARGET_INFO_GPU_METRICS (typeId INTEGER, metricId INTEGER, metricName TEXT);
        CREATE TABLE GPU_METRICS (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL);
        """
    )
    conn.executemany(
        "INSERT INTO StringIds VALUES (?, ?)",
        [
            (1, "ampere_bf16_gemm"),
            (2, "cudaLaunchKernel_v7000"),
            (3, "cudaGraphLaunch_v10000"),
        ],
    )
    conn.execute("INSERT INTO TARGET_INFO_GPU VALUES (0, 'NVIDIA A100-SXM4-40GB')")
    conn.execute("INSERT INTO NVTX_EVENTS VALUES (0, 1000000, 'vllm_decode', NULL)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 200000, 0, 1, 1, NULL)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (200000, 990000, 0)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (990000, 995000, 0, 500000, 1)")
    conn.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)",
        [(0, 1000, 2), (200000, 201000, 3)],
    )
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (210000, 980000)")
    conn.executemany(
        "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?, ?)",
        [
            (1, 5, "Tensor Active [Throughput %]"),
            (1, 18, "DRAM Read Bandwidth [Throughput %]"),
        ],
    )
    conn.executemany(
        "INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)",
        [
            (100_000, 1, 5, 25.0),
            (500_000, 1, 5, 27.0),
            (100_000, 1, 18, 78.0),
            (500_000, 1, 18, 82.0),
        ],
    )
    conn.commit()
    conn.close()

    summary = load_trace_summary(db_path, nvtx_pattern="vllm_*")
    assert summary.gpu_name == "NVIDIA A100-SXM4-40GB"
    assert summary.nvtx_range == "vllm_decode"
    assert summary.window_ms == pytest.approx(1.0)
    assert summary.bubbles.gpu_busy_pct == pytest.approx(99.5)
    assert summary.bubbles.sync_overlap_idle_ms == pytest.approx(0.0)
    assert summary.kernel_count == 1
    assert summary.graph_replays == 1
    assert summary.launch_calls == 1
    assert summary.graph_launch_calls == 1
    assert summary.memcpy_mb == pytest.approx(0.5)
    assert list(summary.categories.keys()) == [
        CUDA_GRAPH_CATEGORY,
        "GEMM / Linear",
        MEMCPY_CATEGORY,
    ]
    assert summary.hw_metrics["dram_read"].p50 == pytest.approx(80.0)
    assert summary.hw_metrics["tensor_active"].p50 == pytest.approx(26.0)
    assert any("HBM bandwidth-bound" in d for d in summary.diagnoses)
