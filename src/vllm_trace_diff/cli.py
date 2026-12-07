"""Command-line entrypoint for vllm-trace-diff."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vllm_trace_diff import __version__
from vllm_trace_diff.diagnostics import diff_traces
from vllm_trace_diff.loader import load_trace_summary
from vllm_trace_diff.render import render_diff, render_inspect


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-trace-diff",
        description="Analyze and diff NVIDIA Nsight Systems (nsys) SQLite traces for LLM serving.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = subparsers.add_parser(
        "inspect",
        help="Analyze a single .sqlite (or .nsys-rep) trace and print a bottleneck breakdown.",
    )
    p_inspect.add_argument("trace", type=Path, help="Path to .sqlite or .nsys-rep trace file.")
    # NVTX (NVIDIA Tools Extension) ranges are named start/end bookmarks emitted by
    # Python/CUDA code (e.g. nvtx.range("vllm_decode")) to mark the exact workload
    # window and exclude model loading, warmup, and teardown noise. When omitted,
    # analysis falls back to the full GPU activity span of the trace.
    p_inspect.add_argument(
        "--nvtx",
        default=None,
        help=(
            "Glob matching an NVTX bookmark range in NVTX_EVENTS (e.g. 'vllm_*') to scope "
            "analysis to that window instead of the full trace (skips warmup/init noise)."
        ),
    )
    p_inspect.add_argument(
        "--format",
        choices=("term", "md", "json"), # Only output format supported is md and json
        default="term",
        help="Output format (default: term).",
    )

    # diff command
    p_diff = subparsers.add_parser(
        "diff",
        help="Compare a baseline and candidate trace (or two NVTX ranges in the same trace).",
    )
    p_diff.add_argument("base", type=Path, help="Baseline .sqlite or .nsys-rep trace file.")
    p_diff.add_argument("head", type=Path, help="Candidate .sqlite or .nsys-rep trace file.")
    # NVTX range filters scope each trace to a specific named bookmark window in
    # NVTX_EVENTS (skipping startup/warmup). Use --nvtx for both sides, or
    # --base-nvtx / --head-nvtx to compare differently named ranges (even in one file).
    p_diff.add_argument(
        "--nvtx",
        default=None,
        help=(
            "Shared NVTX bookmark glob for both base and head (e.g. 'vllm_*'); "
            "omitting analyzes each trace's full GPU span."
        ),
    )
    p_diff.add_argument(
        "--base-nvtx",
        default=None,
        help="Override NVTX bookmark glob for the baseline trace (takes precedence over --nvtx).",
    )
    p_diff.add_argument(
        "--head-nvtx",
        default=None,
        help="Override NVTX bookmark glob for the candidate trace (takes precedence over --nvtx).",
    )
    p_diff.add_argument(
        "--format",
        choices=("term", "md", "json"),
        default="term",
        help="Output format (default: term).",
    )
    p_diff.add_argument(
        "--max-bubble-delta-pct",
        type=float,
        default=None,
        help="Exit with code 2 if GPU idle bubble %% increases by more than this threshold (pp).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        summary = load_trace_summary(args.trace, nvtx_pattern=args.nvtx)
        print(render_inspect(summary, fmt=args.format))
        return 0

    if args.command == "diff":
        base_nvtx = args.base_nvtx if args.base_nvtx is not None else args.nvtx
        head_nvtx = args.head_nvtx if args.head_nvtx is not None else args.nvtx
        # load_trace_summary on both base and head and then get the diffs via diff_traces
        base_summary = load_trace_summary(args.base, nvtx_pattern=base_nvtx)
        head_summary = load_trace_summary(args.head, nvtx_pattern=head_nvtx)
        result = diff_traces(base_summary, head_summary)
        print(render_diff(result, fmt=args.format))

        if (
            args.max_bubble_delta_pct is not None
            and result.idle_delta_pp > args.max_bubble_delta_pct
        ):
            print(
                f"FAIL: GPU idle bubbles regressed by +{result.idle_delta_pp:.2f} pp "
                f"(limit: +{args.max_bubble_delta_pct:.2f} pp)",
                file=sys.stderr,
            )
            return 2
        return 0

    parser.print_help()
    return 1
