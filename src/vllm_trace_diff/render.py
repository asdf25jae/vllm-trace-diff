"""Output renderers for terminal tables, GitHub Markdown, and JSON."""

from __future__ import annotations

from typing import Literal

from vllm_trace_diff.models import TraceDiff, TraceSummary

OutputFormat = Literal["term", "md", "json"]


def render_inspect(summary: TraceSummary, fmt: OutputFormat = "term") -> str:
    """Render a single-trace inspection report.

    TODO (Milestone 4): Implement terminal, GitHub Markdown, and JSON formatting.
    """
    raise NotImplementedError("Inspect renderer will be implemented in Milestone 4.")


def render_diff(diff: TraceDiff, fmt: OutputFormat = "term") -> str:
    """Render a before/after trace comparison report.

    TODO (Milestone 4): Implement terminal, GitHub Markdown, and JSON formatting.
    """
    raise NotImplementedError("Diff renderer will be implemented in Milestone 4.")
