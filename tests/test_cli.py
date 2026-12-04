"""CLI argument parser smoke tests."""

from vllm_trace_diff.cli import build_parser


def test_parse_inspect_args() -> None:
    parser = build_parser()
    args = parser.parse_args(["inspect", "trace.sqlite", "--nvtx", "vllm_*", "--format", "md"])
    assert args.command == "inspect"
    assert str(args.trace) == "trace.sqlite"
    assert args.nvtx == "vllm_*"
    assert args.format == "md"


def test_parse_diff_args_with_per_side_nvtx() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "diff",
            "base.sqlite",
            "head.sqlite",
            "--base-nvtx",
            "vllm_prefill*",
            "--head-nvtx",
            "vllm_decode*",
            "--format",
            "json",
            "--max-bubble-delta-pct",
            "5.0",
        ]
    )
    assert args.command == "diff"
    assert args.base_nvtx == "vllm_prefill*"
    assert args.head_nvtx == "vllm_decode*"
    assert args.format == "json"
    assert args.max_bubble_delta_pct == 5.0
