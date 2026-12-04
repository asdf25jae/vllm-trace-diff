# `vllm-trace-diff`

A lightweight, zero-dependency Python CLI that parses **NVIDIA Nsight Systems (`nsys`) `.sqlite` exports** (or auto-exports `.nsys-rep` files) to produce LLM-serving GPU breakdowns, idle-bubble diagnostics, and PR-ready before/after diffs for `vLLM` / `SGLang`.

> **Status:** Initial scaffold (`v0.1.0-dev`). See [`docs/design.md`](docs/design.md) for the two-pager architecture and implementation plan.

## Why?

Comparing two `nsys` traces for a `vLLM` performance PR usually means downloading large `.nsys-rep` files and eyeballing two GUI windows side-by-side—or writing ad-hoc SQL scripts that miss CUDA Graph replays (`CUPTI_ACTIVITY_KIND_GRAPH_TRACE`) or double-count overlapping streams.

`vllm-trace-diff` focuses on fast, trustworthy CLI analysis:
- **CUDA-Graph aware:** Unions `KERNEL`, `GRAPH_TRACE`, and `MEMCPY` intervals without double-counting node-level graph traces.
- **Merged-stream GPU Busy & Idle Bubbles:** Sweep-line interval merging per GPU, with idle-gap sync-stall attribution (ignoring normal CPU waits while the GPU is busy).
- **LLM-serving kernel taxonomy:** Groups raw CUDA kernels into GEMM, Attention, KV-Cache Ops, Norm/RoPE/Activation, Sampling, Collective Comms (NCCL), CUDA Graph Replays, and Memcpy.
- **Hardware counters (`GPU_METRICS`):** Dynamically resolves `Tensor Active %`, `DRAM Read/Write BW %`, and `SMs Active %` via `TARGET_INFO_GPU_METRICS`.
- **PR-ready output:** Terminal tables, GitHub Markdown (`--format md`), and JSON (`--format json`) for CI regression checks.

## Quickstart (Dev)

```bash
uv sync
uv run vllm-trace-diff --help
uv run pytest
```

## Planned CLI Usage

```bash
# Single-trace health breakdown (.sqlite or .nsys-rep)
vllm-trace-diff inspect trace_1b_decode.sqlite --nvtx "vllm_*"

# Before/after diff across two traces (PR-ready Markdown)
vllm-trace-diff diff trace_2_decode_eager.sqlite trace_1b_decode.sqlite \
    --nvtx "vllm_*" \
    --format md

# Diff two NVTX ranges inside the same trace
vllm-trace-diff diff run.sqlite run.sqlite \
    --base-nvtx "vllm_prefill*" \
    --head-nvtx "vllm_decode*"
```
