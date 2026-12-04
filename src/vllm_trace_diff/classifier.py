"""LLM-serving CUDA kernel taxonomy classifier."""

from __future__ import annotations

import re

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
        "Collective Comms",
        re.compile(
            r"nccl|cross_device_reduce|all_reduce|all_gather|reduce_scatter|all_to_all",
            re.I,
        ),
    ),
]


def classify_kernel(name: str) -> str:
    """Map a CUDA kernel shortName/demangledName into an LLM-serving bucket."""
    for category, pattern in DEFAULT_CATEGORY_RULES:
        if pattern.search(name):
            return category
    return "Other Kernels"
