"""Output renderers for terminal tables, GitHub Markdown, and JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from vllm_trace_diff.models import TraceDiff, TraceSummary

OutputFormat = Literal["term", "md", "json"]

_HW_DISPLAY_LABELS: list[tuple[str, str]] = [
    ("sm_active", "SMs Active (p50 / p95)"),
    ("tensor_active", "Tensor Core Active (p50 / p95)"),
    ("dram_read", "HBM DRAM Read BW (p50 / p95)"),
    ("dram_write", "HBM DRAM Write BW (p50 / p95)"),
    ("pcie_rx", "PCIe RX Throughput (p50 / p95)"),
    ("pcie_tx", "PCIe TX Throughput (p50 / p95)"),
]


def _format_table_term(
    headers: list[str],
    rows: list[list[str]],
    right_align: set[int] | None = None,
) -> str:
    """Render an aligned plain-ASCII table with zero external dependencies."""
    right_align = right_align or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            if len(cell) > widths[idx]:
                widths[idx] = len(cell)

    def _fmt_row(cells: list[str]) -> str:
        parts = [
            cell.rjust(widths[i]) if i in right_align else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


def _format_table_md(
    headers: list[str],
    rows: list[list[str]],
    right_align: set[int] | None = None,
) -> str:
    """Render a GitHub Flavored Markdown table."""
    right_align = right_align or set()
    header_line = "| " + " | ".join(headers) + " |"
    align_cells = [
        "---:" if i in right_align else ":---" for i in range(len(headers))
    ]
    align_line = "| " + " | ".join(align_cells) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, align_line, *row_lines])


def _fmt_pct_change(base: float, head: float) -> str:
    if base == 0.0:
        if head == 0.0:
            return "0.0%"
        return "n/a"
    delta_pct = ((head - base) / base) * 100.0
    return f"{delta_pct:+.1f}%"


def _fmt_count_delta(base: int, head: int) -> str:
    if base == 0:
        if head == 0:
            return "0"
        return f"+{head:,}"
    delta_pct = ((head - base) / base) * 100.0
    return f"{delta_pct:+.1f}%"


def _fmt_hw_pair(summary: TraceSummary, key: str) -> str:
    metric = summary.hw_metrics.get(key)
    if metric is None:
        return "n/a"
    return f"{metric.p50:.1f}% / {metric.p95:.1f}%"


def _fmt_hw_delta(base: TraceSummary, head: TraceSummary, key: str) -> str:
    bm = base.hw_metrics.get(key)
    hm = head.hw_metrics.get(key)
    if bm is None or hm is None:
        return "n/a"
    return f"{hm.p50 - bm.p50:+.1f} pp / {hm.p95 - bm.p95:+.1f} pp"


def _sync_idle_pct(summary: TraceSummary) -> float:
    if summary.window_ms <= 0.0:
        return 0.0
    return (summary.bubbles.sync_overlap_idle_ms / summary.window_ms) * 100.0


def _build_inspect_rows(summary: TraceSummary) -> list[list[str]]:
    b = summary.bubbles
    sync_pct = _sync_idle_pct(summary)
    rows: list[list[str]] = [
        ["Window Duration", f"{summary.window_ms:,.2f} ms"],
        ["GPU Busy (merged streams)", f"{b.gpu_busy_ms:,.2f} ms ({b.gpu_busy_pct:.2f}%)"],
        ["GPU Idle Bubbles", f"{b.gpu_idle_ms:,.2f} ms ({b.gpu_idle_pct:.2f}%)"],
        [
            "Idle Gaps (>20 us / total)",
            f"{b.sig_gaps_20us:,} / {b.total_gaps:,} (p95={b.p95_gap_us:.1f} us, "
            f"max={b.max_gap_ms:.2f} ms)",
        ],
        [
            "Sync Overlapping GPU Idle",
            f"{b.sync_overlap_idle_ms:,.2f} ms ({sync_pct:.2f}% of window)",
        ],
        ["CUDA Kernel Launches", f"{summary.launch_calls:,} ({summary.kernel_count:,} kernels)"],
        ["CUDA Graph Replays", f"{summary.graph_replays:,} ({summary.graph_launch_calls:,} calls)"],
        ["Memcpy Volume", f"{summary.memcpy_mb:,.2f} MB"],
    ]
    for key, label in _HW_DISPLAY_LABELS:
        if key in summary.hw_metrics:
            rows.append([label, _fmt_hw_pair(summary, key)])
    return rows


def _build_inspect_category_rows(summary: TraceSummary) -> list[list[str]]:
    total_ms = sum(cat.total_ms for cat in summary.categories.values())
    rows: list[list[str]] = []
    for cat in summary.categories.values():
        share = (cat.total_ms / total_ms) * 100.0 if total_ms > 0.0 else 0.0
        rows.append([cat.category, f"{cat.total_ms:,.2f} ms", f"{share:.1f}%", f"{cat.count:,}"])
    return rows


def _build_diff_rows(diff: TraceDiff, *, include_diagnosis: bool = True) -> list[list[str]]:
    base = diff.base
    head = diff.head
    if diff.wall_speedup > 0.0 and diff.wall_delta_pct < 0.0:
        wall_delta = f"{diff.wall_delta_pct:+.1f}% ({diff.wall_speedup:.2f}x faster)"
    elif diff.wall_speedup > 0.0 and diff.wall_delta_pct > 0.0:
        wall_delta = f"{diff.wall_delta_pct:+.1f}% ({1.0 / diff.wall_speedup:.2f}x slower)"
    else:
        wall_delta = f"{diff.wall_delta_pct:+.1f}%"

    base_sync_pct = _sync_idle_pct(base)
    head_sync_pct = _sync_idle_pct(head)
    sync_delta_pp = head_sync_pct - base_sync_pct

    rows: list[list[str]] = [
        [
            "Window Duration",
            f"{base.window_ms:,.2f} ms",
            f"{head.window_ms:,.2f} ms",
            wall_delta,
        ],
        [
            "GPU Busy % (merged streams)",
            f"{base.bubbles.gpu_busy_pct:.2f}%",
            f"{head.bubbles.gpu_busy_pct:.2f}%",
            f"{diff.busy_delta_pp:+.2f} pp",
        ],
        [
            "GPU Idle Bubbles %",
            f"{base.bubbles.gpu_idle_pct:.2f}%",
            f"{head.bubbles.gpu_idle_pct:.2f}%",
            f"{diff.idle_delta_pp:+.2f} pp",
        ],
        [
            "Idle Gaps (>20 us)",
            f"{base.bubbles.sig_gaps_20us:,}",
            f"{head.bubbles.sig_gaps_20us:,}",
            _fmt_count_delta(base.bubbles.sig_gaps_20us, head.bubbles.sig_gaps_20us),
        ],
        [
            "Sync Overlapping GPU Idle",
            f"{base.bubbles.sync_overlap_idle_ms:,.2f} ms ({base_sync_pct:.2f}%)",
            f"{head.bubbles.sync_overlap_idle_ms:,.2f} ms ({head_sync_pct:.2f}%)",
            f"{sync_delta_pp:+.2f} pp",
        ],
        [
            "CUDA Kernel Launches",
            f"{base.launch_calls:,}",
            f"{head.launch_calls:,}",
            _fmt_count_delta(base.launch_calls, head.launch_calls),
        ],
        [
            "CUDA Graph Replays",
            f"{base.graph_replays:,}",
            f"{head.graph_replays:,}",
            _fmt_count_delta(base.graph_replays, head.graph_replays),
        ],
        [
            "Memcpy Volume",
            f"{base.memcpy_mb:,.2f} MB",
            f"{head.memcpy_mb:,.2f} MB",
            f"{head.memcpy_mb - base.memcpy_mb:+.2f} MB",
        ],
    ]

    for key, label in _HW_DISPLAY_LABELS:
        if key in base.hw_metrics or key in head.hw_metrics:
            rows.append(
                [
                    label,
                    _fmt_hw_pair(base, key),
                    _fmt_hw_pair(head, key),
                    _fmt_hw_delta(base, head, key),
                ]
            )

    if include_diagnosis:
        base_diag = base.diagnoses[0] if base.diagnoses else "n/a"
        head_diag = head.diagnoses[0] if head.diagnoses else "n/a"
        rows.append(["Diagnosis", base_diag, head_diag, "—"])
    return rows


def _build_diff_category_rows(diff: TraceDiff) -> list[list[str]]:
    all_cats = set(diff.base.categories) | set(diff.head.categories)
    ordered = sorted(
        all_cats,
        key=lambda c: -max(
            diff.base.categories[c].total_ms if c in diff.base.categories else 0.0,
            diff.head.categories[c].total_ms if c in diff.head.categories else 0.0,
        ),
    )
    rows: list[list[str]] = []
    for cat in ordered:
        b_ms = diff.base.categories[cat].total_ms if cat in diff.base.categories else 0.0
        h_ms = diff.head.categories[cat].total_ms if cat in diff.head.categories else 0.0
        delta_ms = h_ms - b_ms
        rows.append(
            [
                cat,
                f"{b_ms:,.2f} ms",
                f"{h_ms:,.2f} ms",
                f"{delta_ms:+,.2f} ms ({_fmt_pct_change(b_ms, h_ms)})",
            ]
        )
    return rows


def render_inspect(summary: TraceSummary, fmt: OutputFormat = "term") -> str:
    """Render a single-trace inspection report in ``term``, ``md``, or ``json`` format."""
    if fmt == "json":
        return json.dumps(asdict(summary), indent=2)
    if fmt not in ("term", "md"):
        raise ValueError(f"Unsupported output format: {fmt!r} (expected 'term', 'md', or 'json')")

    trace_name = Path(summary.path).name
    overview_rows = _build_inspect_rows(summary)
    cat_rows = _build_inspect_category_rows(summary)

    if fmt == "md":
        sections = [
            f"### Trace Inspect: `{trace_name}`",
            f"- **GPU:** `{summary.gpu_name}` | **Window:** `{summary.nvtx_range}` "
            f"(`{summary.window_ms:,.2f} ms`)",
            "",
            _format_table_md(["Metric", "Value"], overview_rows, right_align={1}),
        ]
        if cat_rows:
            sections.extend(
                [
                    "",
                    "#### LLM Kernel & GPU Breakdown",
                    _format_table_md(
                        ["Category", "Stream Time", "Share", "Calls"],
                        cat_rows,
                        right_align={1, 2, 3},
                    ),
                ]
            )
        if summary.diagnoses:
            sections.extend(["", "#### Diagnosis"])
            sections.extend(f"- {note}" for note in summary.diagnoses)
        return "\n".join(sections)

    # fmt == "term"
    sections = [
        f"Trace Inspect: {trace_name}",
        f"GPU: {summary.gpu_name} | Window: {summary.nvtx_range} ({summary.window_ms:,.2f} ms)",
        "",
        _format_table_term(["Metric", "Value"], overview_rows, right_align={1}),
    ]
    if cat_rows:
        sections.extend(
            [
                "",
                "LLM Kernel & GPU Breakdown:",
                _format_table_term(
                    ["Category", "Stream Time", "Share", "Calls"],
                    cat_rows,
                    right_align={1, 2, 3},
                ),
            ]
        )
    if summary.diagnoses:
        sections.extend(["", "Diagnosis:"])
        sections.extend(f"  - {note}" for note in summary.diagnoses)
    return "\n".join(sections)


def render_diff(diff: TraceDiff, fmt: OutputFormat = "term") -> str:
    """Render a before/after trace comparison report in ``term``, ``md``, or ``json`` format."""
    if fmt == "json":
        return json.dumps(asdict(diff), indent=2)
    if fmt not in ("term", "md"):
        raise ValueError(f"Unsupported output format: {fmt!r} (expected 'term', 'md', or 'json')")

    base_name = Path(diff.base.path).name
    head_name = Path(diff.head.path).name
    gpu_banner = (
        diff.base.gpu_name
        if diff.base.gpu_name == diff.head.gpu_name
        else f"{diff.base.gpu_name} -> {diff.head.gpu_name}"
    )

    summary_rows = _build_diff_rows(diff, include_diagnosis=(fmt == "md"))
    cat_rows = _build_diff_category_rows(diff)

    if fmt == "md":
        sections = [
            f"### Trace Diff: `{base_name}` vs. `{head_name}`",
            f"- **GPU:** `{gpu_banner}`",
            f"- **Baseline:** `{base_name}` (`{diff.base.nvtx_range}`)",
            f"- **Candidate:** `{head_name}` (`{diff.head.nvtx_range}`)",
            "",
            _format_table_md(
                ["Metric", f"Baseline (`{base_name}`)", f"Candidate (`{head_name}`)", "Delta"],
                summary_rows,
                right_align={1, 2, 3},
            ),
        ]
        if cat_rows:
            sections.extend(
                [
                    "",
                    "#### LLM Kernel & GPU Category Breakdown",
                    _format_table_md(
                        ["Category", "Baseline", "Candidate", "Delta"],
                        cat_rows,
                        right_align={1, 2, 3},
                    ),
                ]
            )
        if diff.summary_notes:
            sections.extend(["", "#### Summary Notes"])
            sections.extend(f"- {note}" for note in diff.summary_notes)
        return "\n".join(sections)

    # fmt == "term"
    sections = [
        f"Trace Diff: {base_name} vs. {head_name}",
        f"GPU: {gpu_banner}",
        f"Baseline : {base_name} ({diff.base.nvtx_range})",
        f"Candidate: {head_name} ({diff.head.nvtx_range})",
        "",
        _format_table_term(
            ["Metric", "Baseline", "Candidate", "Delta"],
            summary_rows,
            right_align={1, 2, 3},
        ),
    ]
    if cat_rows:
        sections.extend(
            [
                "",
                "LLM Kernel & GPU Category Breakdown:",
                _format_table_term(
                    ["Category", "Baseline", "Candidate", "Delta"],
                    cat_rows,
                    right_align={1, 2, 3},
                ),
            ]
        )
    if diff.base.diagnoses or diff.head.diagnoses:
        base_diag = "; ".join(diff.base.diagnoses) if diff.base.diagnoses else "n/a"
        head_diag = "; ".join(diff.head.diagnoses) if diff.head.diagnoses else "n/a"
        sections.extend(
            [
                "",
                "Diagnosis:",
                f"  Baseline : {base_diag}",
                f"  Candidate: {head_diag}",
            ]
        )
    if diff.summary_notes:
        sections.extend(["", "Summary Notes:"])
        sections.extend(f"  - {note}" for note in diff.summary_notes)
    return "\n".join(sections)
