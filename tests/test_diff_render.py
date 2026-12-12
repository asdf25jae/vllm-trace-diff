"""Unit and end-to-end CLI tests for Milestone 4: diff_traces and renderers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from vllm_trace_diff.cli import main
from vllm_trace_diff.diagnostics import diff_traces
from vllm_trace_diff.models import BubbleStats, CategoryBreakdown, HwMetricStats, TraceSummary
from vllm_trace_diff.render import render_diff, render_inspect


def _make_summary(
    *,
    path: str = "trace.sqlite",
    gpu_name: str = "NVIDIA A100-SXM4-40GB",
    nvtx_range: str = "vllm_decode",
    window_ms: float = 1000.0,
    gpu_idle_pct: float = 1.0,
    sig_gaps_20us: int = 5,
    sync_overlap_idle_ms: float = 1.0,
    launch_calls: int = 200,
    graph_replays: int = 100,
    memcpy_mb: float = 0.2,
    categories: dict[str, CategoryBreakdown] | None = None,
    hw_metrics: dict[str, HwMetricStats] | None = None,
    diagnoses: list[str] | None = None,
) -> TraceSummary:
    busy_pct = 100.0 - gpu_idle_pct
    return TraceSummary(
        path=path,
        gpu_name=gpu_name,
        nvtx_range=nvtx_range,
        window_ms=window_ms,
        bubbles=BubbleStats(
            gpu_busy_ms=window_ms * busy_pct / 100.0,
            gpu_idle_ms=window_ms * gpu_idle_pct / 100.0,
            gpu_busy_pct=busy_pct,
            gpu_idle_pct=gpu_idle_pct,
            total_gaps=sig_gaps_20us + 10,
            sig_gaps_20us=sig_gaps_20us,
            p95_gap_us=12.0,
            max_gap_ms=1.5,
            sync_overlap_idle_ms=sync_overlap_idle_ms,
        ),
        kernel_count=launch_calls,
        graph_replays=graph_replays,
        launch_calls=launch_calls,
        graph_launch_calls=graph_replays,
        memcpy_mb=memcpy_mb,
        categories=categories
        if categories is not None
        else {"GEMM / Linear": CategoryBreakdown("GEMM / Linear", 500.0, 100)},
        hw_metrics=hw_metrics if hw_metrics is not None else {},
        diagnoses=diagnoses if diagnoses is not None else ["Balanced"],
    )


def _write_mini_sqlite(
    db_path: Path,
    *,
    nvtx_label: str,
    window_ns: int,
    busy_ns: int,
    graph_replays: int = 0,
    tensor_p50: float = 25.0,
    dram_p50: float = 80.0,
) -> Path:
    """Create a minimal end-to-end synthetic nsys SQLite trace for CLI integration tests."""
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
    conn.execute("INSERT INTO NVTX_EVENTS VALUES (0, ?, ?, NULL)", (window_ns, nvtx_label))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, ?, 0, 1, 1, NULL)", (busy_ns,))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (0, 1000, 2)")
    for idx in range(graph_replays):
        conn.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (?, ?, 0)",
            (idx * 1000, idx * 1000 + 500),
        )
        conn.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, 3)",
            (idx * 1000, idx * 1000 + 100),
        )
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
            (1000, 1, 5, tensor_p50),
            (1000, 1, 18, dram_p50),
        ],
    )
    conn.commit()
    conn.close()
    return db_path


def test_diff_traces_speedup_and_summary_notes() -> None:
    base = _make_summary(
        path="eager.sqlite",
        window_ms=3000.0,
        gpu_idle_pct=50.0,
        sig_gaps_20us=20000,
        launch_calls=50000,
        graph_replays=0,
        memcpy_mb=1.0,
        categories={"GEMM / Linear": CategoryBreakdown("GEMM / Linear", 1400.0, 20000)},
        hw_metrics={
            "tensor_active": HwMetricStats(5.0, 30.0, 12.0, 100),
            "dram_read": HwMetricStats(16.0, 95.0, 36.0, 100),
        },
        diagnoses=["CPU-launch bound"],
    )
    head = _make_summary(
        path="cudagraph.sqlite",
        window_ms=1500.0,
        gpu_idle_pct=1.0,
        sig_gaps_20us=20,
        launch_calls=2000,
        graph_replays=150,
        memcpy_mb=25.0,
        categories={"CUDA Graph Replay": CategoryBreakdown("CUDA Graph Replay", 1450.0, 150)},
        hw_metrics={
            "tensor_active": HwMetricStats(26.0, 31.0, 24.0, 100),
            "dram_read": HwMetricStats(80.0, 95.0, 74.0, 100),
        },
        diagnoses=["HBM bandwidth-bound"],
    )

    diff = diff_traces(base, head)
    assert diff.wall_speedup == pytest.approx(2.0)
    assert diff.wall_delta_pct == pytest.approx(-50.0)
    assert diff.busy_delta_pp == pytest.approx(49.0)
    assert diff.idle_delta_pp == pytest.approx(-49.0)

    joined = "\n".join(diff.summary_notes)
    assert "2.00x faster" in joined
    assert "GPU idle bubbles reduced" in joined
    assert "CUDA Graph replays 0 -> 150" in joined
    assert "Tensor Active p50 shifted +21.0 pp" in joined
    assert "HBM DRAM Read BW p50 shifted +64.0 pp" in joined
    assert "Memcpy volume shifted +24.0 MB" in joined
    assert "Largest category shift" in joined


def test_diff_traces_regression_and_no_delta_and_zero_window() -> None:
    base = _make_summary(window_ms=1000.0, gpu_idle_pct=5.0, sync_overlap_idle_ms=5.0)
    slower = _make_summary(window_ms=2000.0, gpu_idle_pct=30.0, sync_overlap_idle_ms=250.0)
    reg = diff_traces(base, slower)
    assert reg.wall_speedup == pytest.approx(0.5)
    assert reg.wall_delta_pct == pytest.approx(100.0)
    assert any("2.00x slower" in n for n in reg.summary_notes)
    assert any("Sync overlapping GPU idle shifted" in n for n in reg.summary_notes)

    same = diff_traces(base, base)
    assert same.wall_speedup == pytest.approx(1.0)
    assert same.summary_notes == [
        "No significant performance deltas detected between baseline and candidate"
    ]

    zero = _make_summary(window_ms=0.0)
    zdiff = diff_traces(zero, zero)
    assert zdiff.wall_speedup == pytest.approx(1.0)
    assert zdiff.wall_delta_pct == pytest.approx(0.0)


def test_render_inspect_and_diff_all_formats() -> None:
    base = _make_summary(path="/tmp/base.sqlite", gpu_name="NVIDIA A100-SXM4-40GB")
    head = _make_summary(
        path="/tmp/head.sqlite",
        gpu_name="NVIDIA H100-SXM5-80GB",
        window_ms=500.0,
        hw_metrics={"tensor_active": HwMetricStats(70.0, 90.0, 68.0, 50)},
    )
    diff = diff_traces(base, head)

    # Inspect formats
    term_i = render_inspect(head, fmt="term")
    assert "Trace Inspect: head.sqlite" in term_i
    assert "Tensor Core Active (p50 / p95)" in term_i
    assert "GEMM / Linear" in term_i

    md_i = render_inspect(head, fmt="md")
    assert "### Trace Inspect: `head.sqlite`" in md_i
    assert "| Metric | Value |" in md_i

    json_i = json.loads(render_inspect(head, fmt="json"))
    assert json_i["window_ms"] == pytest.approx(500.0)
    assert json_i["hw_metrics"]["tensor_active"]["p50"] == pytest.approx(70.0)

    # Diff formats
    term_d = render_diff(diff, fmt="term")
    assert "NVIDIA A100-SXM4-40GB -> NVIDIA H100-SXM5-80GB" in term_d
    assert "2.00x faster" in term_d
    assert "Diagnosis:\n  Baseline :" in term_d

    md_d = render_diff(diff, fmt="md")
    assert "### Trace Diff: `base.sqlite` vs. `head.sqlite`" in md_d
    assert "| Metric | Baseline (`base.sqlite`) | Candidate (`head.sqlite`) | Delta |" in md_d

    json_d = json.loads(render_diff(diff, fmt="json"))
    assert json_d["wall_speedup"] == pytest.approx(2.0)

    with pytest.raises(ValueError, match="Unsupported output format"):
        render_inspect(head, fmt="xml")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported output format"):
        render_diff(diff, fmt="xml")  # type: ignore[arg-type]


def test_cli_end_to_end_inspect_diff_and_ci_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Fast healthy trace: 90% busy (10% idle)
    fast = _write_mini_sqlite(
        tmp_path / "fast.sqlite",
        nvtx_label="vllm_fast",
        window_ns=1_000_000,
        busy_ns=900_000,
        graph_replays=5,
    )
    # Slow regressed trace: 50% busy (50% idle -> +40 pp idle bubble regression)
    slow = _write_mini_sqlite(
        tmp_path / "slow.sqlite",
        nvtx_label="vllm_slow",
        window_ns=2_000_000,
        busy_ns=1_000_000,
        graph_replays=0,
    )

    # 1. inspect --format md
    rc = main(["inspect", str(fast), "--nvtx", "vllm_*", "--format", "md"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "### Trace Inspect: `fast.sqlite`" in out
    assert "90.00%" in out

    # 2. diff --format json (improving: slow -> fast) passes CI gate
    rc = main(
        [
            "diff",
            str(slow),
            str(fast),
            "--nvtx",
            "vllm_*",
            "--format",
            "json",
            "--max-bubble-delta-pct",
            "5.0",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["wall_speedup"] == pytest.approx(2.0)
    assert payload["idle_delta_pp"] == pytest.approx(-40.0)

    # 3. diff --max-bubble-delta-pct fails with exit code 2 on regression (fast -> slow)
    rc = main(
        [
            "diff",
            str(fast),
            str(slow),
            "--base-nvtx",
            "vllm_fast",
            "--head-nvtx",
            "vllm_slow",
            "--format",
            "term",
            "--max-bubble-delta-pct",
            "5.0",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "Trace Diff: fast.sqlite vs. slow.sqlite" in captured.out
    assert "FAIL: GPU idle bubbles regressed by +40.00 pp (limit: +5.00 pp)" in captured.err
