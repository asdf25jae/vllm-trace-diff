"""Unit tests for SQLite schema loading, NVTX windowing, and GPU metric ID lookup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from vllm_trace_diff.hw_metrics import resolve_metric_ids
from vllm_trace_diff.loader import (
    GraphTraceEvent,
    KernelEvent,
    RawTraceWindow,
    RuntimeLaunchCounts,
    compute_trace_bubbles,
    ensure_sqlite_path,
    get_gpu_name,
    load_raw_trace,
    open_readonly_sqlite,
    resolve_time_window,
)


def _create_synthetic_trace(
    db_path: Path,
    *,
    include_graph_table: bool = True,
    include_hw_metrics: bool = True,
) -> Path:
    """Create a realistic mini nsys SQLite database matching real nsys schemas."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER,
            end INTEGER,
            deviceId INTEGER,
            shortName INTEGER,
            demangledName INTEGER,
            graphNodeId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INTEGER,
            end INTEGER,
            deviceId INTEGER,
            bytes INTEGER,
            copyKind INTEGER
        );
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER, name TEXT, label TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INTEGER, end INTEGER);
        """
    )

    if include_graph_table:
        cur.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (
                start INTEGER,
                end INTEGER,
                deviceId INTEGER
            )
            """
        )

    if include_hw_metrics:
        cur.execute(
            """
            CREATE TABLE TARGET_INFO_GPU_METRICS (
                typeId INTEGER,
                sourceId INTEGER,
                typeName TEXT,
                metricId INTEGER,
                metricName TEXT
            )
            """
        )

    cur.executemany(
        "INSERT INTO StringIds (id, value) VALUES (?, ?)",
        [
            (1, "ampere_bf16_s16816gemm_bf16_64"),
            (2, "flash_fwd_splitkv_kernel"),
            (3, "vllm_interned_nvtx"),
            (10, "cudaLaunchKernel_v7000"),
            (11, "cuLaunchKernelEx"),
            (12, "cudaGraphLaunch_v10000"),
            (13, "cudaMemcpyAsync_v3020"),
        ],
    )
    cur.execute("INSERT INTO TARGET_INFO_GPU (id, name) VALUES (0, 'NVIDIA A100-SXM4-40GB')")
    cur.executemany(
        "INSERT INTO ENUM_CUDA_MEMCPY_OPER (id, name, label) VALUES (?, ?, ?)",
        [(1, "CUDA_MEMCPY_KIND_HTOD", "Host-to-Device")],
    )

    # NVTX windows: one inline text range [1000, 3000], one interned textId range [3500, 4500],
    # plus a point marker with end=NULL that must be ignored.
    cur.executemany(
        "INSERT INTO NVTX_EVENTS (start, end, text, textId) VALUES (?, ?, ?, ?)",
        [
            (1000, 3000, "vllm_decode_step", None),
            (3500, 4500, None, 3),
            (500, None, "point_marker", None),
        ],
    )

    # Kernels: one before window, two inside/overlapping [1000, 3000], one after window.
    cur.executemany(
        """
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
            (start, end, deviceId, shortName, demangledName, graphNodeId)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (100, 500, 0, 1, 1, None),
            (900, 1400, 0, 1, 1, None),
            (1500, 2200, 0, 2, 2, None),
            (3600, 4200, 0, 2, 2, 99),
        ],
    )

    if include_graph_table:
        cur.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start, end, deviceId) VALUES (?, ?, ?)",
            [
                (2300, 2900, 0),
                (5000, 5500, 0),
            ],
        )

    cur.executemany(
        """
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY (start, end, deviceId, bytes, copyKind)
        VALUES (?, ?, ?, ?, ?)
        """,
        [(1450, 1490, 0, 4096, 1)],
    )

    cur.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, end, nameId) VALUES (?, ?, ?)",
        [
            (1050, 1080, 10),  # cudaLaunchKernel
            (1480, 1495, 11),  # cuLaunchKernelEx
            (2250, 2280, 12),  # cudaGraphLaunch
            (1440, 1445, 13),  # cudaMemcpyAsync (not a launch)
            (4000, 4050, 10),  # outside [1000, 3000]
        ],
    )

    cur.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start, end) VALUES (?, ?)",
        [(2200, 2300), (6000, 6200)],
    )

    if include_hw_metrics:
        cur.executemany(
            """
            INSERT INTO TARGET_INFO_GPU_METRICS (typeId, sourceId, typeName, metricId, metricName)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (77, 0, "A100", 3, "SMs Active [Throughput %]"),
                (77, 0, "A100", 5, "Tensor Active [Throughput %]"),
                (77, 0, "A100", 18, "DRAM Read Bandwidth [Throughput %]"),
                (77, 0, "A100", 19, "DRAM Write Bandwidth [Throughput %]"),
                (77, 0, "A100", 20, "PCIe RX Throughput [Throughput %]"),
                (77, 0, "A100", 23, "PCIe TX Throughput [Throughput %]"),
            ],
        )

    conn.commit()
    conn.close()
    return db_path


def test_load_raw_trace_with_nvtx_glob(tmp_path: Path) -> None:
    db_path = _create_synthetic_trace(tmp_path / "sample.sqlite")
    raw = load_raw_trace(db_path, nvtx_pattern="vllm_decode*")

    assert raw.gpu_name == "NVIDIA A100-SXM4-40GB"
    assert raw.nvtx_range == "vllm_decode_step"
    assert (raw.t0, raw.t1) == (1000, 3000)
    assert raw.window_ms == pytest.approx(0.002)

    assert len(raw.kernels) == 2
    assert [k.short_name for k in raw.kernels] == [
        "ampere_bf16_s16816gemm_bf16_64",
        "flash_fwd_splitkv_kernel",
    ]
    assert len(raw.graph_traces) == 1
    assert raw.graph_traces[0].start == 2300
    assert len(raw.memcpys) == 1
    assert raw.memcpys[0].bytes == 4096
    assert raw.memcpys[0].copy_kind == "Host-to-Device"

    assert raw.runtime.kernel_launches == 2
    assert raw.runtime.graph_launches == 1
    assert raw.sync_intervals == [(2200, 2300)]

    assert raw.hw_metric_ids["sm_active"] == [(77, 3)]
    assert raw.hw_metric_ids["tensor_active"] == [(77, 5)]
    assert raw.hw_metric_ids["dram_read"] == [(77, 18)]
    assert raw.hw_metric_ids["pcie_rx"] == [(77, 20)]


def test_nvtx_interned_text_id_and_multi_match(tmp_path: Path) -> None:
    db_path = _create_synthetic_trace(tmp_path / "sample.sqlite")
    with open_readonly_sqlite(db_path) as conn:
        label, t0, t1 = resolve_time_window(conn, nvtx_pattern="*interned*")
        assert (label, t0, t1) == ("vllm_interned_nvtx", 3500, 4500)

        # Matching both vllm_* ranges spans [min(start), max(end)].
        multi_label, mt0, mt1 = resolve_time_window(conn, nvtx_pattern="vllm_*")
        assert multi_label == "vllm_* (2 ranges)"
        assert (mt0, mt1) == (1000, 4500)


def test_nvtx_fallback_to_full_trace_and_unmatched_error(tmp_path: Path) -> None:
    db_path = _create_synthetic_trace(tmp_path / "sample.sqlite")
    with open_readonly_sqlite(db_path) as conn:
        label, t0, t1 = resolve_time_window(conn, nvtx_pattern=None)
        assert label == "<full trace>"
        assert (t0, t1) == (100, 5500)

        with pytest.raises(ValueError, match="vllm_decode_step"):
            resolve_time_window(conn, nvtx_pattern="does_not_exist*")


def test_missing_optional_tables_degrade_cleanly(tmp_path: Path) -> None:
    db_path = _create_synthetic_trace(
        tmp_path / "eager_no_metrics.sqlite",
        include_graph_table=False,
        include_hw_metrics=False,
    )
    raw = load_raw_trace(db_path, nvtx_pattern="vllm_decode*")
    assert raw.graph_traces == []
    assert raw.hw_metric_ids == {}
    assert len(raw.kernels) == 2


def test_readonly_and_unsupported_extensions(tmp_path: Path) -> None:
    db_path = _create_synthetic_trace(tmp_path / "ro.sqlite")
    conn = open_readonly_sqlite(db_path)
    try:
        assert get_gpu_name(conn) == "NVIDIA A100-SXM4-40GB"
        assert resolve_metric_ids(conn)["tensor_active"] == [(77, 5)]
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE should_fail (x INT)")
    finally:
        conn.close()

    with pytest.raises(FileNotFoundError):
        open_readonly_sqlite(tmp_path / "missing.sqlite")

    with pytest.raises(ValueError, match="Unsupported trace file extension"):
        ensure_sqlite_path(tmp_path / "trace.csv")


def test_compute_trace_bubbles_includes_graph_trace_in_default_mode(tmp_path: Path) -> None:
    db_path = _create_synthetic_trace(tmp_path / "sample.sqlite")
    raw = load_raw_trace(db_path, nvtx_pattern="vllm_decode*")
    # Window [1000, 3000] (2000 ns):
    #   kernels clipped: [1000, 1400] (400 ns), [1500, 2200] (700 ns)
    #   memcpy:          [1450, 1490] (40 ns)
    #   graph_trace:     [2300, 2900] (600 ns) — must be included since graph_node_id is None!
    #   Total busy = 1740 ns (87.0%), idle = 260 ns (13.0%)
    #   Idle gaps: [1400, 1450], [1490, 1500], [2200, 2300], [2900, 3000]
    #   Sync event [2200, 2300] completely overlaps idle gap [2200, 2300] -> 100 ns (0.0001 ms)
    bubbles = compute_trace_bubbles(raw)
    assert bubbles.gpu_busy_pct == pytest.approx(87.0)
    assert bubbles.gpu_idle_pct == pytest.approx(13.0)
    assert bubbles.total_gaps == 4
    assert bubbles.sync_overlap_idle_ms == pytest.approx(0.0001)


def test_compute_trace_bubbles_deduplicates_node_level_graph_trace() -> None:
    # --cuda-graph-trace=node populates BOTH node kernels (graph_node_id != None)
    # AND the enclosing GRAPH_TRACE [0, 1_000_000]. We must exclude GRAPH_TRACE so the
    # 200 us intra-graph gap [400_000, 600_000] is preserved instead of masked!
    raw = RawTraceWindow(
        path="node_trace.sqlite",
        gpu_name="NVIDIA A100-SXM4-40GB",
        nvtx_range="vllm_decode",
        t0=0,
        t1=1_000_000,
        tables=frozenset(),
        kernels=[
            KernelEvent(0, 400_000, 0, "gemm", "gemm", graph_node_id=1),
            KernelEvent(600_000, 1_000_000, 0, "attn", "attn", graph_node_id=2),
        ],
        graph_traces=[GraphTraceEvent(0, 1_000_000, 0)],
        memcpys=[],
        runtime=RuntimeLaunchCounts(kernel_launches=0, graph_launches=1),
        sync_intervals=[],
        hw_metric_ids={},
    )
    bubbles = compute_trace_bubbles(raw)
    assert bubbles.gpu_busy_pct == pytest.approx(80.0)
    assert bubbles.gpu_idle_pct == pytest.approx(20.0)
    assert bubbles.total_gaps == 1
    assert bubbles.max_gap_ms == pytest.approx(0.2)


def test_graph_node_id_zero_does_not_drop_graph_trace() -> None:
    # Older nsys versions can emit graphNodeId=0 (instead of NULL) for regular kernels.
    # Zero must NOT trigger node-level deduplication or drop GRAPH_TRACE spans.
    raw = RawTraceWindow(
        path="legacy_trace.sqlite",
        gpu_name="NVIDIA A100-SXM4-40GB",
        nvtx_range="vllm_decode",
        t0=0,
        t1=1_000_000,
        tables=frozenset(),
        kernels=[KernelEvent(0, 100_000, 0, "gemm", "gemm", graph_node_id=0)],
        graph_traces=[GraphTraceEvent(200_000, 1_000_000, 0)],
        memcpys=[],
        runtime=RuntimeLaunchCounts(kernel_launches=1, graph_launches=1),
        sync_intervals=[],
        hw_metric_ids={},
    )
    bubbles = compute_trace_bubbles(raw)
    assert bubbles.gpu_busy_pct == pytest.approx(90.0)
    assert bubbles.gpu_idle_pct == pytest.approx(10.0)
