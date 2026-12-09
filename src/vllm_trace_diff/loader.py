"""Read-only SQLite trace loader, .nsys-rep auto-export, and NVTX windowing."""

from __future__ import annotations

import fnmatch
import shutil
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from vllm_trace_diff.classifier import aggregate_categories
from vllm_trace_diff.diagnostics import diagnose_trace
from vllm_trace_diff.hw_metrics import load_hw_metrics, resolve_metric_ids
from vllm_trace_diff.intervals import Interval, compute_bubble_stats
from vllm_trace_diff.models import BubbleStats, TraceSummary


@dataclass(frozen=True)
class KernelEvent:
    """Single GPU kernel execution row from CUPTI_ACTIVITY_KIND_KERNEL."""

    start: int
    end: int
    device_id: int
    short_name: str
    demangled_name: str
    graph_node_id: int | None = None

    @property
    def name(self) -> str:
        return self.short_name or self.demangled_name


@dataclass(frozen=True)
class GraphTraceEvent:
    """Single CUDA Graph replay row from CUPTI_ACTIVITY_KIND_GRAPH_TRACE."""

    start: int
    end: int
    device_id: int


@dataclass(frozen=True)
class MemcpyEvent:
    """Single GPU memory copy row from CUPTI_ACTIVITY_KIND_MEMCPY."""

    start: int
    end: int
    device_id: int
    bytes: int
    copy_kind: str


@dataclass(frozen=True)
class RuntimeLaunchCounts:
    """CPU-side CUDA launch counts from CUPTI_ACTIVITY_KIND_RUNTIME."""

    kernel_launches: int
    graph_launches: int


@dataclass(frozen=True)
class RawTraceWindow:
    """All window-scoped raw events and metadata loaded from one nsys SQLite trace."""

    path: str
    gpu_name: str
    nvtx_range: str
    t0: int
    t1: int
    tables: frozenset[str]
    kernels: list[KernelEvent]
    graph_traces: list[GraphTraceEvent]
    memcpys: list[MemcpyEvent]
    runtime: RuntimeLaunchCounts
    sync_intervals: list[Interval]
    hw_metric_ids: dict[str, list[tuple[int, int]]]

    @property
    def window_ms(self) -> float:
        return (self.t1 - self.t0) / 1e6


def ensure_sqlite_path(trace_path: Path) -> Path:
    """Return a readable .sqlite path, auto-exporting .nsys-rep when nsys is on PATH."""
    if trace_path.suffix == ".sqlite":
        return trace_path
    if trace_path.suffix == ".nsys-rep":
        nsys_bin = shutil.which("nsys")
        if not nsys_bin:
            raise RuntimeError(
                f"Received {trace_path.name} but `nsys` is not on PATH. "
                "Export it first with: nsys export --type sqlite <file>.nsys-rep"
            )
        out_path = Path(tempfile.gettempdir()) / f"{trace_path.stem}.sqlite"
        subprocess.run(
            [
                nsys_bin,
                "export",
                "--type",
                "sqlite",
                "--force-overwrite",
                "true",
                "-o",
                str(out_path),
                str(trace_path),
            ],
            check=True,
        )
        return out_path
    raise ValueError(
        f"Unsupported trace file extension: {trace_path.suffix} (expected .sqlite or .nsys-rep)"
    )


def open_readonly_sqlite(sqlite_path: Path) -> sqlite3.Connection:
    """Open an nsys SQLite database in read-only URI mode."""
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Trace file not found: {sqlite_path}")
    return sqlite3.connect(f"file:{sqlite_path.resolve()}?mode=ro", uri=True)


def get_table_names(conn: sqlite3.Connection) -> set[str]:
    """Return the set of table names present in the SQLite database."""
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {row[0] for row in rows}


def get_table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Return the set of column names for a given SQLite table."""
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def get_gpu_name(conn: sqlite3.Connection, tables: set[str] | None = None) -> str:
    """Return the GPU hardware banner from TARGET_INFO_GPU (or 'Unknown GPU')."""
    tables = get_table_names(conn) if tables is None else tables
    if "TARGET_INFO_GPU" not in tables:
        return "Unknown GPU"
    rows = conn.execute(
        "SELECT DISTINCT name FROM TARGET_INFO_GPU WHERE name IS NOT NULL"
    ).fetchall()
    names = [str(row[0]).strip() for row in rows if row[0]]
    return ", ".join(names) if names else "Unknown GPU"


def list_nvtx_ranges(
    conn: sqlite3.Connection,
    tables: set[str] | None = None,
) -> list[tuple[str, int, int]]:
    """Return completed ``(label, start_ns, end_ns)`` NVTX ranges sorted by start time."""
    tables = get_table_names(conn) if tables is None else tables
    if "NVTX_EVENTS" not in tables:
        return []

    nvtx_cols = get_table_columns(conn, "NVTX_EVENTS")
    has_string_ids = "StringIds" in tables and "textId" in nvtx_cols

    if has_string_ids and "text" in nvtx_cols:
        query = """
            SELECT COALESCE(n.text, s.value) AS label, n.start, n.end
            FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND n.end > n.start
            ORDER BY n.start ASC
        """
    elif "text" in nvtx_cols:
        query = """
            SELECT text AS label, start, end
            FROM NVTX_EVENTS
            WHERE end IS NOT NULL AND end > start
            ORDER BY start ASC
        """
    else:
        return []

    rows = conn.execute(query).fetchall()
    return [(str(label), int(start), int(end)) for label, start, end in rows if label]


def resolve_time_window(
    conn: sqlite3.Connection,
    nvtx_pattern: str | None = None,
    tables: set[str] | None = None,
) -> tuple[str, int, int]:
    """Resolve the analysis ``(label, t0_ns, t1_ns)`` window from NVTX or full GPU span.

    Examples:
        - Single NVTX match:
          ``resolve_time_window(conn, "vllm_*")``
          -> ``("vllm_b8_p32_o128_cudagraph", 35822343, 1618436719)``
        - Multiple NVTX matches (spans earliest start to latest end):
          ``resolve_time_window(conn, "step_*")``
          -> ``("step_* (4 ranges)", 1000, 9500)``
        - No ``--nvtx`` given (falls back to full GPU activity span):
          ``resolve_time_window(conn, None)``
          -> ``("<full trace>", 100, 5500)``
    """
    tables = get_table_names(conn) if tables is None else tables

    if nvtx_pattern is not None:
        all_ranges = list_nvtx_ranges(conn, tables)
        matches = [
            (label, start, end)
            for label, start, end in all_ranges
            if fnmatch.fnmatchcase(label, nvtx_pattern)
        ]
        if not matches:
            available = list(dict.fromkeys(label for label, _, _ in all_ranges))[:10]
            if available:
                avail_str = ", ".join(repr(name) for name in available)
                raise ValueError(
                    f"No NVTX range matched pattern {nvtx_pattern!r}. "
                    f"Available NVTX ranges: {avail_str}"
                )
            raise ValueError(
                f"No NVTX range matched pattern {nvtx_pattern!r} "
                "(trace contains no completed NVTX_EVENTS ranges)."
            )
        if len(matches) == 1:
            return matches[0]
        unique_labels = {label for label, _, _ in matches}
        label_prefix = next(iter(unique_labels)) if len(unique_labels) == 1 else nvtx_pattern
        t0 = min(start for _, start, _ in matches)
        t1 = max(end for _, _, end in matches)
        return (f"{label_prefix} ({len(matches)} ranges)", t0, t1)

    gpu_tables = [
        table
        for table in (
            "CUPTI_ACTIVITY_KIND_KERNEL",
            "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
            "CUPTI_ACTIVITY_KIND_MEMCPY",
        )
        if table in tables
    ]
    starts: list[int] = []
    ends: list[int] = []
    for table in gpu_tables:
        row = conn.execute(f"SELECT MIN(start), MAX(end) FROM {table}").fetchone()
        if row and row[0] is not None and row[1] is not None:
            starts.append(int(row[0]))
            ends.append(int(row[1]))

    if not starts or not ends:
        raise ValueError("Trace contains no GPU activity (KERNEL, GRAPH_TRACE, or MEMCPY).")

    t0, t1 = min(starts), max(ends)
    if t1 <= t0:
        raise ValueError(f"Resolved empty GPU time window: [{t0}, {t1}]")
    return ("<full trace>", t0, t1)


def load_kernel_events(
    conn: sqlite3.Connection,
    t0: int,
    t1: int,
    tables: set[str] | None = None,
) -> list[KernelEvent]:
    """Query GPU kernel executions overlapping ``[t0, t1]``."""
    tables = get_table_names(conn) if tables is None else tables
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        return []

    cols = get_table_columns(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
    graph_node_expr = "k.graphNodeId" if "graphNodeId" in cols else "NULL"

    if "StringIds" in tables:
        query = f"""
            SELECT
                k.start,
                k.end,
                k.deviceId,
                COALESCE(s_short.value, s_dem.value, '') AS short_name,
                COALESCE(s_dem.value, s_short.value, '') AS demangled_name,
                {graph_node_expr} AS graph_node_id
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds s_short ON k.shortName = s_short.id
            LEFT JOIN StringIds s_dem ON k.demangledName = s_dem.id
            WHERE k.end > ? AND k.start < ?
            ORDER BY k.start ASC
        """
    else:
        query = f"""
            SELECT
                k.start,
                k.end,
                k.deviceId,
                CAST(k.shortName AS TEXT) AS short_name,
                CAST(k.demangledName AS TEXT) AS demangled_name,
                {graph_node_expr} AS graph_node_id
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            WHERE k.end > ? AND k.start < ?
            ORDER BY k.start ASC
        """

    rows = conn.execute(query, (t0, t1)).fetchall()
    return [
        KernelEvent(
            start=int(start),
            end=int(end),
            device_id=int(device_id),
            short_name=str(short_name or ""),
            demangled_name=str(demangled_name or ""),
            graph_node_id=int(graph_node_id) if graph_node_id is not None else None,
        )
        for start, end, device_id, short_name, demangled_name, graph_node_id in rows
        if end > start
    ]


def load_graph_trace_events(
    conn: sqlite3.Connection,
    t0: int,
    t1: int,
    tables: set[str] | None = None,
) -> list[GraphTraceEvent]:
    """Query CUDA Graph replays overlapping ``[t0, t1]``."""
    tables = get_table_names(conn) if tables is None else tables
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" not in tables:
        return []

    rows = conn.execute(
        """
        SELECT start, end, deviceId
        FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE
        WHERE end > ? AND start < ?
        ORDER BY start ASC
        """,
        (t0, t1),
    ).fetchall()
    return [
        GraphTraceEvent(start=int(start), end=int(end), device_id=int(device_id))
        for start, end, device_id in rows
        if end > start
    ]


def load_memcpy_events(
    conn: sqlite3.Connection,
    t0: int,
    t1: int,
    tables: set[str] | None = None,
) -> list[MemcpyEvent]:
    """Query GPU memory copy events overlapping ``[t0, t1]``."""
    tables = get_table_names(conn) if tables is None else tables
    if "CUPTI_ACTIVITY_KIND_MEMCPY" not in tables:
        return []

    if "ENUM_CUDA_MEMCPY_OPER" in tables:
        query = """
            SELECT
                m.start,
                m.end,
                m.deviceId,
                COALESCE(m.bytes, 0),
                COALESCE(e.label, e.name, 'Unknown')
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m
            LEFT JOIN ENUM_CUDA_MEMCPY_OPER e ON m.copyKind = e.id
            WHERE m.end > ? AND m.start < ?
            ORDER BY m.start ASC
        """
    else:
        query = """
            SELECT
                start,
                end,
                deviceId,
                COALESCE(bytes, 0),
                'kind_' || CAST(copyKind AS TEXT)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE end > ? AND start < ?
            ORDER BY start ASC
        """

    rows = conn.execute(query, (t0, t1)).fetchall()
    return [
        MemcpyEvent(
            start=int(start),
            end=int(end),
            device_id=int(device_id),
            bytes=int(nbytes),
            copy_kind=str(copy_kind),
        )
        for start, end, device_id, nbytes, copy_kind in rows
        if end > start
    ]


def load_runtime_launch_counts(
    conn: sqlite3.Connection,
    t0: int,
    t1: int,
    tables: set[str] | None = None,
) -> RuntimeLaunchCounts:
    """Count CPU-side kernel launches and CUDA graph launches overlapping ``[t0, t1]``.

    Captures both CUDA Runtime (``cudaLaunchKernel*``, ``cudaGraphLaunch*``) and CUDA Driver
    (``cuLaunchKernel*`` / ``cuLaunchKernelEx``, ``cuGraphLaunch*``) APIs used by Triton and
    FlashAttention, while ignoring non-launch calls such as ``cudaMemcpyAsync*``.

    Example:
        On ``trace_1b_decode.sqlite`` (``vllm_*``):
        ``1080 cudaLaunchKernel_v7000 + 1031 cuLaunchKernelEx`` -> ``kernel_launches=2111``;
        ``156 cudaGraphLaunch_v10000`` -> ``graph_launches=156``.
    """
    tables = get_table_names(conn) if tables is None else tables
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables or "StringIds" not in tables:
        return RuntimeLaunchCounts(kernel_launches=0, graph_launches=0)

    rows = conn.execute(
        """
        SELECT s.value, COUNT(*)
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId = s.id
        WHERE r.end > ? AND r.start < ?
          AND (
              s.value LIKE 'cudaLaunchKernel%'
              OR s.value LIKE 'cuLaunchKernel%'
              OR s.value LIKE 'cudaGraphLaunch%'
              OR s.value LIKE 'cuGraphLaunch%'
          )
        GROUP BY s.value
        """,
        (t0, t1),
    ).fetchall()

    kernel_launches = 0
    graph_launches = 0
    for api_name, count in rows:
        if api_name.startswith(("cudaGraphLaunch", "cuGraphLaunch")):
            graph_launches += int(count)
        elif api_name.startswith(("cudaLaunchKernel", "cuLaunchKernel")):
            kernel_launches += int(count)

    return RuntimeLaunchCounts(
        kernel_launches=kernel_launches,
        graph_launches=graph_launches,
    )


def load_sync_events(
    conn: sqlite3.Connection,
    t0: int,
    t1: int,
    tables: set[str] | None = None,
) -> list[Interval]:
    """Query host/device synchronization intervals overlapping ``[t0, t1]``."""
    tables = get_table_names(conn) if tables is None else tables
    if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" not in tables:
        return []

    rows = conn.execute(
        """
        SELECT start, end
        FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION
        WHERE end > ? AND start < ? AND end > start
        ORDER BY start ASC
        """,
        (t0, t1),
    ).fetchall()
    return [(int(start), int(end)) for start, end in rows]


def _load_raw_from_conn(
    conn: sqlite3.Connection,
    trace_path: Path,
    nvtx_pattern: str | None = None,
) -> RawTraceWindow:
    """Extract a RawTraceWindow from an already-open read-only SQLite connection."""
    tables = get_table_names(conn)
    gpu_name = get_gpu_name(conn, tables)
    nvtx_range, t0, t1 = resolve_time_window(conn, nvtx_pattern=nvtx_pattern, tables=tables)
    kernels = load_kernel_events(conn, t0, t1, tables)
    graph_traces = load_graph_trace_events(conn, t0, t1, tables)
    memcpys = load_memcpy_events(conn, t0, t1, tables)
    runtime = load_runtime_launch_counts(conn, t0, t1, tables)
    sync_intervals = load_sync_events(conn, t0, t1, tables)
    hw_metric_ids = resolve_metric_ids(conn, tables)

    return RawTraceWindow(
        path=str(trace_path),
        gpu_name=gpu_name,
        nvtx_range=nvtx_range,
        t0=t0,
        t1=t1,
        tables=frozenset(tables),
        kernels=kernels,
        graph_traces=graph_traces,
        memcpys=memcpys,
        runtime=runtime,
        sync_intervals=sync_intervals,
        hw_metric_ids=hw_metric_ids,
    )


def load_raw_trace(trace_path: Path, nvtx_pattern: str | None = None) -> RawTraceWindow:
    """Open an nsys trace read-only, resolve ``[t0, t1]``, and load all window-scoped events.

    Example:
        ``raw = load_raw_trace(Path("trace_1b_decode.sqlite"), nvtx_pattern="vllm_*")``
        - ``raw.gpu_name``   -> ``"NVIDIA A100-SXM4-40GB"``
        - ``raw.window_ms``  -> ``1582.61``
        - ``len(raw.kernels)`` / ``len(raw.graph_traces)`` -> ``2111`` / ``156``
    """
    sqlite_path = ensure_sqlite_path(trace_path)
    with closing(open_readonly_sqlite(sqlite_path)) as conn:
        return _load_raw_from_conn(conn, trace_path, nvtx_pattern=nvtx_pattern)


def build_device_gpu_intervals(raw: RawTraceWindow) -> dict[int, list[Interval]]:
    """Collect GPU busy intervals per deviceId, deduplicating node-level CUDA graph traces.

    When a trace was captured with ``--cuda-graph-trace=node``, ``CUPTI_ACTIVITY_KIND_KERNEL``
    contains individual graph-node kernels (``graph_node_id is not None``) alongside the enclosing
    ``CUPTI_ACTIVITY_KIND_GRAPH_TRACE`` span. In that mode we exclude ``GRAPH_TRACE`` spans for
    that device so intra-graph micro-gaps are preserved instead of papered over.

    Example:
        >>> # Node-level trace: graph_node_id=1 on GPU 0 drops the enclosing GRAPH_TRACE (0, 1000).
        >>> raw = RawTraceWindow(
        ...     path="t.sqlite", gpu_name="A100", nvtx_range="vllm", t0=0, t1=1000,
        ...     tables=frozenset(),
        ...     kernels=[KernelEvent(0, 400, 0, "gemm", "gemm", graph_node_id=1)],
        ...     graph_traces=[GraphTraceEvent(0, 1000, 0)],
        ...     memcpys=[MemcpyEvent(700, 800, 0, 1024, "Host-to-Device")],
        ...     runtime=RuntimeLaunchCounts(0, 1), sync_intervals=[], hw_metric_ids={},
        ... )
        >>> build_device_gpu_intervals(raw)
        {0: [(0, 400), (700, 800)]}
    """
    by_device: dict[int, list[Interval]] = defaultdict(list)
    devices_with_graph_nodes: set[int] = set()

    for kernel in raw.kernels:
        by_device[kernel.device_id].append((kernel.start, kernel.end))
        # Guard against older nsys versions storing 0 instead of NULL for non-graph kernels.
        if kernel.graph_node_id is not None and kernel.graph_node_id > 0:
            devices_with_graph_nodes.add(kernel.device_id)

    for graph in raw.graph_traces:
        if graph.device_id not in devices_with_graph_nodes:
            by_device[graph.device_id].append((graph.start, graph.end))

    for memcpy in raw.memcpys:
        by_device[memcpy.device_id].append((memcpy.start, memcpy.end))

    return dict(by_device)


def compute_trace_bubbles(raw: RawTraceWindow) -> BubbleStats:
    """Compute merged-stream GPU busy/idle and idle-overlap sync stats for a RawTraceWindow.

    Example:
        >>> raw = RawTraceWindow(
        ...     path="t.sqlite", gpu_name="A100", nvtx_range="vllm", t0=0, t1=1_000_000,
        ...     tables=frozenset(),
        ...     kernels=[KernelEvent(0, 500_000, 0, "gemm", "gemm")],
        ...     graph_traces=[GraphTraceEvent(600_000, 1_000_000, 0)],
        ...     memcpys=[], runtime=RuntimeLaunchCounts(1, 1),
        ...     sync_intervals=[(500_000, 550_000)], hw_metric_ids={},
        ... )
        >>> b = compute_trace_bubbles(raw)
        >>> (b.gpu_busy_pct, b.gpu_idle_pct, b.total_gaps, b.sync_overlap_idle_ms)
        (90.0, 10.0, 1, 0.05)
    """
    device_intervals = build_device_gpu_intervals(raw)
    return compute_bubble_stats(
        device_intervals,
        raw.t0,
        raw.t1,
        sync_intervals=raw.sync_intervals,
    )


def load_trace_summary(trace_path: Path, nvtx_pattern: str | None = None) -> TraceSummary:
    """Parse an nsys .sqlite (or .nsys-rep) trace into a normalized TraceSummary.

    Opens the trace once in read-only mode, extracts window-scoped events and hardware counter
    percentiles, merges GPU intervals for busy/idle bubble stats, aggregates LLM kernel and
    memcpy categories, and attaches rule-based bottleneck diagnoses.

    Example:
        ``summary = load_trace_summary(Path("trace_1b_decode.sqlite"), nvtx_pattern="vllm_*")``
        - ``summary.bubbles.gpu_busy_pct`` -> ``99.13``
        - ``summary.hw_metrics["dram_read"].p50`` -> ``80.0``
        - ``summary.diagnoses`` -> ``["HBM bandwidth-bound (decode-like: ...)"]``
    """
    sqlite_path = ensure_sqlite_path(trace_path)
    with closing(open_readonly_sqlite(sqlite_path)) as conn:
        raw = _load_raw_from_conn(conn, trace_path, nvtx_pattern=nvtx_pattern)
        hw_metrics = load_hw_metrics(conn, raw.t0, raw.t1, set(raw.tables))

    bubbles = compute_trace_bubbles(raw)
    categories, memcpy_mb = aggregate_categories(
        raw.kernels,
        raw.graph_traces,
        raw.memcpys,
        raw.t0,
        raw.t1,
    )

    summary = TraceSummary(
        path=raw.path,
        gpu_name=raw.gpu_name,
        nvtx_range=raw.nvtx_range,
        window_ms=raw.window_ms,
        bubbles=bubbles,
        kernel_count=len(raw.kernels),
        graph_replays=len(raw.graph_traces),
        launch_calls=raw.runtime.kernel_launches,
        graph_launch_calls=raw.runtime.graph_launches,
        memcpy_mb=memcpy_mb,
        categories=categories,
        hw_metrics=hw_metrics,
    )
    summary.diagnoses = diagnose_trace(summary)
    return summary
