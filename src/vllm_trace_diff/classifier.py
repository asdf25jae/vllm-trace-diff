"""LLM-serving CUDA kernel taxonomy classifier and stream-time aggregator."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Protocol

from vllm_trace_diff.models import CategoryBreakdown

COMMS_CATEGORY = "Collective Comms"
CUDA_GRAPH_CATEGORY = "CUDA Graph Replay"
MEMCPY_CATEGORY = "Memcpy"
OTHER_CATEGORY = "Other Kernels"

DEFAULT_CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "GEMM / Linear",
        re.compile(r"gemm|cutlass|cublas|nvjet|splitkreduce|marlin|machina|fp8_gemm", re.I),
    ),
    (
        "Attention",
        re.compile(
            r"flash_fwd|flash_bwd|fmha|paged_attention|flashinfer|batchdecode|batchprefill",
            re.I,
        ),
    ),
    (
        "KV-Cache Ops",
        re.compile(r"reshape_and_cache|copy_blocks|swap_blocks|concat_and_cache", re.I),
    ),
    (
        "Norm / RoPE / Act",
        re.compile(
            r"rms_norm|layer_norm|rotary_embedding|act_and_mul|silu|gelu|elementwise",
            re.I,
        ),
    ),
    (
        "Sampling / Logits",
        re.compile(r"gumbel_sample|topk|topp|radixsort|softmax|argmax", re.I),
    ),
    (
        COMMS_CATEGORY,
        re.compile(
            r"nccl|cross_device_reduce|all_reduce|all_gather|reduce_scatter|all_to_all",
            re.I,
        ),
    ),
]


class _KernelLike(Protocol):
    start: int
    end: int
    device_id: int
    short_name: str
    demangled_name: str
    graph_node_id: int | None


class _GraphTraceLike(Protocol):
    start: int
    end: int
    device_id: int


class _MemcpyLike(Protocol):
    start: int
    end: int
    device_id: int
    bytes: int


def classify_kernel(name: str) -> str:
    """Map a CUDA kernel shortName/demangledName into an LLM-serving bucket.

    Example:
        >>> classify_kernel("flash_fwd_splitkv_kernel")
        'Attention'
        >>> classify_kernel("ampere_bf16_s16816gemm_bf16_64")
        'GEMM / Linear'
    """
    for category, pattern in DEFAULT_CATEGORY_RULES:
        if pattern.search(name):
            return category
    return OTHER_CATEGORY


def classify_kernel_names(short_name: str, demangled_name: str = "") -> str:
    """Classify a kernel using ``short_name`` first, falling back to ``demangled_name``.

    Some CUDA kernels have generic short names (e.g. ``kernel_entry``) while their full
    demangled C++ signature exposes the actual op (e.g. ``vllm::rms_norm_kernel``).

    Example:
        >>> classify_kernel_names("kernel_entry", "void vllm::rms_norm_kernel<half>()")
        'Norm / RoPE / Act'
    """
    category = classify_kernel(short_name)
    if category == OTHER_CATEGORY and demangled_name and demangled_name != short_name:
        return classify_kernel(demangled_name)
    return category


def aggregate_categories(
    kernels: Sequence[_KernelLike],
    graph_traces: Sequence[_GraphTraceLike],
    memcpys: Sequence[_MemcpyLike],
    t0: int,
    t1: int,
) -> tuple[dict[str, CategoryBreakdown], float]:
    """Aggregate clipped GPU stream time and counts into LLM-serving buckets.

    Returns ``(categories, memcpy_mb)`` where ``categories`` is sorted by ``total_ms``
    descending. On any device where node-level CUDA Graph kernels (``graph_node_id > 0``)
    are present, enclosing ``GRAPH_TRACE`` rows are skipped to avoid double-counting.

    Example:
        >>> from types import SimpleNamespace
        >>> ks = [SimpleNamespace(start=0, end=600_000, device_id=0, short_name="cutlass_gemm",
        ...                       demangled_name="cutlass_gemm", graph_node_id=None)]
        >>> gs = [SimpleNamespace(start=600_000, end=900_000, device_id=0)]
        >>> ms = [SimpleNamespace(start=900_000, end=1_000_000, device_id=0, bytes=2_000_000)]
        >>> cats, mb = aggregate_categories(ks, gs, ms, t0=0, t1=1_000_000)
        >>> (list(cats.keys()), cats["GEMM / Linear"].total_ms, mb)
        (['GEMM / Linear', 'CUDA Graph Replay', 'Memcpy'], 0.6, 2.0)
    """
    totals_ns: dict[str, int] = defaultdict(int)
    counts: dict[str, int] = defaultdict(int)
    devices_with_graph_nodes: set[int] = set()

    for kernel in kernels:
        if kernel.graph_node_id is not None and kernel.graph_node_id > 0:
            devices_with_graph_nodes.add(kernel.device_id)
        cs = max(kernel.start, t0)
        ce = min(kernel.end, t1)
        if ce <= cs:
            continue
        bucket = classify_kernel_names(kernel.short_name, kernel.demangled_name)
        totals_ns[bucket] += ce - cs
        counts[bucket] += 1

    for graph in graph_traces:
        if graph.device_id in devices_with_graph_nodes:
            continue
        cs = max(graph.start, t0)
        ce = min(graph.end, t1)
        if ce <= cs:
            continue
        totals_ns[CUDA_GRAPH_CATEGORY] += ce - cs
        counts[CUDA_GRAPH_CATEGORY] += 1

    memcpy_bytes = 0
    for memcpy in memcpys:
        cs = max(memcpy.start, t0)
        ce = min(memcpy.end, t1)
        if ce <= cs:
            continue
        totals_ns[MEMCPY_CATEGORY] += ce - cs
        counts[MEMCPY_CATEGORY] += 1
        memcpy_bytes += memcpy.bytes

    ordered = sorted(totals_ns.items(), key=lambda item: (-item[1], item[0]))
    categories = {
        cat: CategoryBreakdown(category=cat, total_ms=dur_ns / 1e6, count=counts[cat])
        for cat, dur_ns in ordered
    }
    return categories, memcpy_bytes / 1e6
