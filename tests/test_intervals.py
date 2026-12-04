"""Unit tests for sweep-line interval merging, idle gaps, and sync-stall overlap."""

from vllm_trace_diff.classifier import classify_kernel
from vllm_trace_diff.intervals import (
    clip_intervals,
    extract_idle_gaps,
    merge_intervals,
    overlap_duration_ns,
)


def test_merge_overlapping_streams() -> None:
    # Two overlapping GPU streams should not double-count busy time.
    intervals = [(10, 50), (30, 70), (70, 80), (100, 120)]
    assert merge_intervals(intervals) == [(10, 80), (100, 120)]


def test_clip_and_extract_idle_gaps() -> None:
    raw = [(0, 25), (40, 60), (90, 130)]
    clipped = clip_intervals(raw, t0=10, t1=100)
    merged = merge_intervals(clipped)
    assert merged == [(10, 25), (40, 60), (90, 100)]
    assert extract_idle_gaps(merged, t0=10, t1=100) == [(25, 40), (60, 90)]


def test_sync_overlap_ignores_busy_gpu_time() -> None:
    # Healthy CUDA-graph replay: GPU busy [0, 1000], CPU in cudaStreamSynchronize [10, 1000].
    # True sync stall overlapping GPU idle time must be 0!
    gpu_busy = merge_intervals([(0, 1000)])
    idle_gaps = extract_idle_gaps(gpu_busy, t0=0, t1=1000)
    sync_events = [(10, 1000)]
    assert overlap_duration_ns(idle_gaps, sync_events) == 0

    # Actual sync stall: GPU idle [500, 700] while CPU is blocked in sync [450, 650].
    gpu_busy_stalled = merge_intervals([(0, 500), (700, 1000)])
    idle_gaps_stalled = extract_idle_gaps(gpu_busy_stalled, t0=0, t1=1000)
    assert overlap_duration_ns(idle_gaps_stalled, [(450, 650)]) == 150


def test_kernel_classifier_known_vllm_kernels() -> None:
    assert classify_kernel("ampere_bf16_s16816gemm_bf16_64_5") == "GEMM / Linear"
    assert classify_kernel("flash_fwd_splitkv_kernel") == "Attention"
    assert classify_kernel("reshape_and_cache_flash_kernel") == "KV-Cache Ops"
    assert classify_kernel("fused_add_rms_norm_kernel") == "Norm / RoPE / Act"
    assert classify_kernel("_gumbel_sample_kernel") == "Sampling / Logits"
    assert classify_kernel("ncclDevKernel_AllReduce_Sum_bf16") == "Collective Comms"
    assert classify_kernel("some_custom_helper_kernel") == "Other Kernels"
