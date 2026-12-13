# `vllm-trace-diff`

[![CI](https://github.com/asdf25jae/vllm-trace-diff/actions/workflows/ci.yml/badge.svg)](https://github.com/asdf25jae/vllm-trace-diff/actions/workflows/ci.yml)

A lightweight, **zero-dependency** Python CLI that parses **NVIDIA Nsight Systems (`nsys`) `.sqlite` exports** (or auto-exports `.nsys-rep` files) to produce LLM-serving GPU breakdowns, idle-bubble diagnostics, and PR-ready before/after diffs.

Works with **any** workload profiled by `nsys` — `vLLM`, `SGLang`, `TensorRT-LLM`, or custom PyTorch/Triton inference loops (with built-in kernel taxonomy rules tuned for LLM serving).

---

## Why?

Comparing two `nsys` traces for a performance PR usually means downloading multi-hundred-MB `.nsys-rep` files and eyeballing two GUI windows side-by-side—or writing throwaway SQL scripts that miss CUDA Graph replays (`CUPTI_ACTIVITY_KIND_GRAPH_TRACE`), double-count overlapping streams, or falsely flag normal async sync waits.

`vllm-trace-diff` turns raw `nsys` SQLite databases into trustworthy CLI / Markdown / JSON reports in `< 1s`:

- **CUDA-Graph aware:** Unions `KERNEL`, `GRAPH_TRACE`, and `MEMCPY` intervals, while automatically deduplicating enclosing `GRAPH_TRACE` spans when `--cuda-graph-trace=node` kernels (`graphNodeId > 0`) are present.
- **Merged-stream GPU Busy & Idle Bubbles:** Per-GPU $O(N \log N)$ sweep-line interval merging so concurrent compute + async memcpy never exceeds 100%, plus exact idle-gap distributions (`>20 µs`, p95, max).
- **Zero-false-positive sync stalls:** Intersects `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION` with *GPU idle gaps only*, avoiding false alarms when the CPU blocks in `cudaStreamSynchronize` while a CUDA Graph keeps the GPU 99% busy.
- **LLM-serving kernel taxonomy:** Groups raw CUDA kernels into `GEMM / Linear`, `Attention`, `KV-Cache Ops`, `Norm / RoPE / Act`, `Sampling / Logits`, `Collective Comms`, `CUDA Graph Replay`, and `Memcpy` (+ total MB transferred).
- **Hardware counters (`GPU_METRICS`):** Dynamically resolves `SMs Active`, `Tensor Active`, `DRAM Read/Write BW`, and `PCIe RX/TX` by name via `TARGET_INFO_GPU_METRICS` (degrading cleanly when captured without `--gpu-metrics-devices=all`).
- **PR & CI ready:** Compact aligned terminal tables (`--format term`), GitHub Flavored Markdown (`--format md`), structured JSON (`--format json`), and an optional `--max-bubble-delta-pct` exit-code-`2` regression gate.

---

## Scope & Compatibility

- **Engine-agnostic (`vLLM`, `SGLang`, `TensorRT-LLM`, and more):** Because `nsys` records standard CUDA/CUPTI tables (`KERNEL`, `GRAPH_TRACE`, `MEMCPY`, `RUNTIME`, `SYNCHRONIZATION`, `NVTX_EVENTS`, `GPU_METRICS`), `vllm-trace-diff` works out of the box on **any** CUDA workload profiled with Nsight Systems—including `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp` (CUDA), HuggingFace `transformers`, and custom PyTorch/Triton loops.
  - The built-in kernel taxonomy in `classifier.py` already covers shared LLM kernels (`FlashAttention`, `FlashInfer`, `cuBLAS`/`CUTLASS`/`Marlin`, `NCCL`, `RMSNorm`/`RoPE`/`SiLU`/`GELU`). Any engine-specific custom kernels fall back cleanly into `Other Kernels` without affecting busy/idle bubbles, hardware counters, or diff calculations.
- **Trace format (`nsys` only):** Reads **NVIDIA Nsight Systems (`.sqlite` or `.nsys-rep`)** traces. It does **not** parse PyTorch Kineto `.json` traces (use Perfetto, Meta HTA, or TraceLens for Kineto).

---

## Install & Run

Requires Python 3.10+ (zero third-party runtime dependencies — pure stdlib `sqlite3`).

```bash
# Run directly from GitHub with uvx (no local clone needed)
uvx --from git+https://github.com/asdf25jae/vllm-trace-diff vllm-trace-diff --help

# Or install globally as a CLI tool
uv tool install git+https://github.com/asdf25jae/vllm-trace-diff

# Or install from a local clone for development
git clone https://github.com/asdf25jae/vllm-trace-diff.git
cd vllm-trace-diff
uv sync
uv run vllm-trace-diff --help
```

---

## Capturing Compatible `nsys` Traces

`vllm-trace-diff` reads `.sqlite` files directly (or auto-runs `nsys export --type sqlite` if passed a `.nsys-rep` file and `nsys` is on `PATH`).

```bash
# 1. Profile your workload (example with vLLM + hardware counters)
export VLLM_WORKER_MULTIPROC_METHOD=spawn
nsys profile \
    -o trace_head \
    --trace=cuda,nvtx \
    --trace-fork-before-exec=true \
    --gpu-metrics-devices=all \
    python your_benchmark.py

# 2. Export to SQLite (or pass trace_head.nsys-rep directly if nsys is installed locally)
nsys export --type sqlite -o trace_head.sqlite trace_head.nsys-rep
```

*(Tip: add `--cuda-graph-trace=node` if you also want per-kernel visibility inside CUDA Graph replays; `vllm-trace-diff` automatically avoids double-counting both `KERNEL` and `GRAPH_TRACE`.)*

---

## CLI Usage

```bash
# Single-trace bottleneck breakdown (.sqlite or .nsys-rep)
vllm-trace-diff inspect trace_1a_prefill.sqlite --nvtx "vllm_*" --format term

# Before/after diff across two traces (PR-ready GitHub Markdown)
vllm-trace-diff diff trace_2_decode_eager.sqlite trace_1b_decode.sqlite \
    --nvtx "vllm_*" \
    --format md

# Diff two different NVTX ranges (even inside the same .sqlite file)
vllm-trace-diff diff run.sqlite run.sqlite \
    --base-nvtx "vllm_prefill*" \
    --head-nvtx "vllm_decode*"

# CI / automated regression gate (exits with code 2 if GPU idle bubbles regress > 5 pp)
vllm-trace-diff diff base.sqlite head.sqlite \
    --nvtx "vllm_*" \
    --format json \
    --max-bubble-delta-pct 5.0
```

---

## Real A100 Output Examples

All examples below are unmodified `--format md` outputs captured on an **NVIDIA A100-SXM4-40GB** running `vLLM` (`Qwen2.5-7B-Instruct`).

### Example 1: Decode — Eager Mode vs. CUDA Graphs (`2.02x faster`)

```bash
vllm-trace-diff diff trace_2_decode_eager.sqlite trace_1b_decode.sqlite --nvtx "vllm_*" --format md
```

> #### Trace Diff: `trace_2_decode_eager.sqlite` vs. `trace_1b_decode.sqlite`
> - **GPU:** `NVIDIA A100-SXM4-40GB`
> - **Baseline:** `trace_2_decode_eager.sqlite` (`vllm_b8_p32_o128_eager`)
> - **Candidate:** `trace_1b_decode.sqlite` (`vllm_b8_p32_o128_cudagraph`)
>
> | Metric | Baseline (`trace_2_decode_eager.sqlite`) | Candidate (`trace_1b_decode.sqlite`) | Delta |
> | :--- | ---: | ---: | ---: |
> | Window Duration | 3,189.26 ms | 1,582.61 ms | -50.4% (2.02x faster) |
> | GPU Busy % (merged streams) | 49.89% | 99.13% | +49.24 pp |
> | GPU Idle Bubbles % | 50.11% | 0.87% | -49.24 pp |
> | Idle Gaps (>20 us) | 20,246 | 19 | -99.9% |
> | Sync Overlapping GPU Idle | 1.59 ms (0.05%) | 6.21 ms (0.39%) | +0.34 pp |
> | CUDA Kernel Launches | 56,059 | 2,111 | -96.2% |
> | CUDA Graph Replays | 0 | 156 | +156 |
> | SMs Active (p50 / p95) | 22.0% / 100.0% | 77.0% / 100.0% | +55.0 pp / +0.0 pp |
> | Tensor Core Active (p50 / p95) | 5.0% / 31.0% | 26.0% / 31.0% | +21.0 pp / +0.0 pp |
> | HBM DRAM Read BW (p50 / p95) | 16.0% / 95.0% | 80.0% / 95.0% | +64.0 pp / +0.0 pp |
> | Diagnosis | CPU-launch bound (50.1% GPU idle, 17,577 kernel launches/s — check CUDA Graph coverage) | HBM bandwidth-bound (decode-like: DRAM Read BW p50=80.0%, Tensor Active p50=26.0%) | — |

### Example 2: Prefill — Uncached vs. Prefix-Cached (`3.88x faster`)

```bash
vllm-trace-diff diff trace_1a_prefill.sqlite trace_1a_prefill_cached.sqlite --nvtx "vllm_*" --format md
```

> #### Trace Diff: `trace_1a_prefill.sqlite` vs. `trace_1a_prefill_cached.sqlite`
> - **GPU:** `NVIDIA A100-SXM4-40GB`
>
> | Metric | Baseline (`trace_1a_prefill.sqlite`) | Candidate (`trace_1a_prefill_cached.sqlite`) | Delta |
> | :--- | ---: | ---: | ---: |
> | Window Duration | 565.89 ms | 145.67 ms | -74.3% (3.88x faster) |
> | GPU Busy % (merged streams) | 95.75% | 82.72% | -13.03 pp |
> | CUDA Kernel Launches | 443 | 190 | -57.1% |
> | Tensor Core Active (p50 / p95) | 91.0% / 97.0% | 26.0% / 92.0% | -65.0 pp / -5.0 pp |
> | HBM DRAM Read BW (p50 / p95) | 19.0% / 84.0% | 48.0% / 95.0% | +29.0 pp / +11.0 pp |
> | Diagnosis | Compute-bound (prefill-like: Tensor Active p50=91.0%, DRAM Read BW p50=19.0%) | Balanced / no single dominant bottleneck detected | — |
>
> **Top Category Shift:** `GEMM / Linear` dropped **-98.5%** (`413.12 ms` → `6.16 ms`), visually confirming prefix-cache reuse skipped prompt prefill compute.

---

## Architecture & Development

See [`docs/design.md`](docs/design.md) for the full design doc, `nsys` SQLite schema reference, and correctness details.

```text
src/vllm_trace_diff/
├── cli.py          # argparse entrypoint (`inspect`, `diff`, CI exit-code gate)
├── loader.py       # read-only SQLite adapter, .nsys-rep auto-export, NVTX windowing
├── intervals.py    # sweep-line interval merger, idle gaps, idle-overlap sync attribution
├── classifier.py   # LLM CUDA kernel taxonomy & stream-time category aggregation
├── hw_metrics.py   # dynamic TARGET_INFO_GPU_METRICS lookup & p50/p95/mean aggregation
├── diagnostics.py  # single-trace bottleneck heuristics & base-vs-head diff engine
├── render.py       # terminal ASCII, GitHub Markdown, and JSON renderers
└── models.py       # core IR dataclasses (TraceSummary, BubbleStats, TraceDiff)
```

### Running Tests & Linter

All tests use fast synthetic SQLite fixtures (no GPU or trace binaries required) and run doctests across `src/`:

```bash
uv run ruff check src tests
uv run pytest -v
```
