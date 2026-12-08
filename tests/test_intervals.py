"""Unit tests for sweep-line interval merging, idle gaps, and sync-stall overlap."""

import pytest

from vllm_trace_diff.classifier import classify_kernel
from vllm_trace_diff.intervals import (
    clip_intervals,
    compute_bubble_stats,
    extract_idle_gaps,
    merge_intervals,
    overlap_duration_ns,
    percentile,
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


def test_compute_bubble_stats_single_gpu_and_sync_overlap() -> None:
    # 1.0 ms window [0, 1_000_000 ns]:
    # Busy spans (with stream overlap): [0, 300_000] U [200_000, 400_000] -> [0, 400_000]
    # Small gap: [400_000, 410_000] (10 us <= 20 us threshold)
    # Busy span: [410_000, 700_000]
    # Large gap: [700_000, 1_000_000] (300 us > 20 us threshold)
    # Total busy = 690_000 ns (69.0%), total idle = 310_000 ns (31.0%)
    device_intervals = {
        0: [(0, 300_000), (200_000, 400_000), (410_000, 700_000)],
    }
    # One sync completely during busy GPU time [50_000, 250_000] (must be ignored!),
    # plus one sync overlapping the idle gap [650_000, 850_000] -> 150_000 ns idle overlap.
    syncs = [(50_000, 250_000), (650_000, 850_000)]

    stats = compute_bubble_stats(device_intervals, t0=0, t1=1_000_000, sync_intervals=syncs)
    assert stats.gpu_busy_ms == pytest.approx(0.69)
    assert stats.gpu_idle_ms == pytest.approx(0.31)
    assert stats.gpu_busy_pct == pytest.approx(69.0)
    assert stats.gpu_idle_pct == pytest.approx(31.0)
    assert stats.total_gaps == 2
    assert stats.sig_gaps_20us == 1
    assert stats.max_gap_ms == pytest.approx(0.3)
    assert stats.p95_gap_us == pytest.approx(285.5)
    assert stats.sync_overlap_idle_ms == pytest.approx(0.15)


def test_compute_bubble_stats_multi_gpu_averages_cleanly() -> None:
    # 1.0 ms window: GPU 0 is 80% busy, GPU 1 is 40% busy -> average 60% busy / 40% idle.
    device_intervals = {
        0: [(0, 800_000)],
        1: [(0, 400_000)],
    }
    stats = compute_bubble_stats(device_intervals, t0=0, t1=1_000_000)
    assert stats.gpu_busy_pct == pytest.approx(60.0)
    assert stats.gpu_idle_pct == pytest.approx(40.0)
    assert stats.total_gaps == 2
    assert stats.sig_gaps_20us == 2
    assert stats.max_gap_ms == pytest.approx(0.6)


def test_compute_bubble_stats_empty_device_intervals() -> None:
    stats = compute_bubble_stats({}, t0=0, t1=1_000_000)
    assert stats.gpu_busy_pct == pytest.approx(0.0)
    assert stats.gpu_idle_pct == pytest.approx(100.0)
    assert stats.total_gaps == 1
    assert stats.max_gap_ms == pytest.approx(1.0)


def test_compute_bubble_stats_full_busy_and_zero_window() -> None:
    # 100% busy GPU: zero idle gaps, zero sync-on-idle overlap.
    full = compute_bubble_stats(
        {0: [(0, 1_000_000)]},
        t0=0,
        t1=1_000_000,
        sync_intervals=[(100_000, 900_000)],
    )
    assert full.gpu_busy_pct == pytest.approx(100.0)
    assert full.gpu_idle_pct == pytest.approx(0.0)
    assert full.total_gaps == 0
    assert full.sig_gaps_20us == 0
    assert full.p95_gap_us == pytest.approx(0.0)
    assert full.max_gap_ms == pytest.approx(0.0)
    assert full.sync_overlap_idle_ms == pytest.approx(0.0)

    # Zero-width or inverted window degrades cleanly to all-zero stats.
    for t0, t1 in ((1_000, 1_000), (2_000, 1_000)):
        zero = compute_bubble_stats({0: [(0, 5_000)]}, t0=t0, t1=t1)
        assert zero.gpu_busy_ms == 0.0
        assert zero.gpu_idle_ms == 0.0
        assert zero.total_gaps == 0


def test_compute_bubble_stats_sig_gap_threshold_boundary() -> None:
    # Exactly 20_000 ns (20 us) is NOT > 20 us; 20_001 ns IS > 20 us.
    device_intervals = {
        0: [
            (0, 100_000),
            (120_000, 200_000),  # gap of exactly 20_000 ns
            (220_001, 300_000),  # gap of 20_001 ns
        ]
    }
    stats = compute_bubble_stats(device_intervals, t0=0, t1=300_000)
    assert stats.total_gaps == 2
    assert stats.sig_gaps_20us == 1


def test_percentile_edge_cases() -> None:
    assert percentile([], 50.0) == 0.0
    assert percentile([42], 95.0) == 42.0
    assert percentile([10, 20, 30, 40], 0.0) == 10.0
    assert percentile([10, 20, 30, 40], 100.0) == 40.0
    assert percentile([10, 20, 30, 40], -10.0) == 10.0
    assert percentile([10, 20, 30, 40], 150.0) == 40.0
