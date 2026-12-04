# Two-Pager Design Doc: `vllm-trace-diff`

**One-liner:** A lightweight, zero-GUI CLI that parses NVIDIA Nsight Systems (`nsys`) `.sqlite` exports to produce LLM-serving GPU breakdowns, idle-bubble diagnostics, and copy-pasteable Markdown diffs for `vLLM` / `SGLang` PR reviews.

**Target build time:** ~10–12 hrs, and testing can be done against the 4 real A100 `.sqlite` traces already in `traces/`.

---

## 1. Problem & Motivation

Every `vLLM` / `SGLang` contributor or ML systems engineer profiling a performance change hits the same friction loop:

1. Capture two `nsys` traces (`baseline.nsys-rep` vs. `candidate.nsys-rep`) on a rented or cluster GPU.
2. Either download multi-hundred-MB traces to click around manually in the Nsight Systems desktop GUI, or run generic `nsys stats` reports that dump 80 raw mangled CUDA kernel rows with zero LLM awareness.
3. Hand-compute GPU idle bubbles, CUDA-graph vs. eager launch overhead, and Tensor Core vs. HBM bandwidth shifts to paste into a GitHub PR.

> [!NOTE]
> **Is this "just" a SQLite query CLI?**
> At the I/O boundary, yes—it reads standard `nsys` SQLite exports (and can optionally invoke `nsys export --type sqlite` if passed a `.nsys-rep`). The real engineering value sits *above* the raw SQL: handling `nsys`'s schema quirks (CUDA Graphs, overlapping streams, unstable `GPU_METRICS` IDs), attributing GPU idle bubbles to CPU/sync/NCCL causes, bucketing raw kernels into LLM phases, and normalizing before/after traces for trustworthy PR diffs.

---

## 2. CLI UX & Concrete Output

### Core Commands

```bash
# Single-trace breakdown (accepts .sqlite or auto-exports .nsys-rep if nsys is on PATH)
vllm-trace-diff inspect trace_1b_decode.sqlite --nvtx "vllm_*"

# Before/after diff across two traces (terminal or PR-ready GitHub Markdown)
vllm-trace-diff diff trace_2_decode_eager.sqlite trace_1b_decode.sqlite \
    --nvtx "vllm_*" \
    --format md

# Diff two different NVTX ranges (even inside the same .sqlite file)
vllm-trace-diff diff run.sqlite run.sqlite \
    --base-nvtx "vllm_prefill*" \
    --head-nvtx "vllm_decode*"

# Optional CI / regression gate
vllm-trace-diff diff base.sqlite head.sqlite --format json --max-bubble-delta-pct 5.0
```

### Example `--format md` Output (Grounded in Your Real A100 Traces)

| Metric | Baseline (`eager`) | Candidate (`cudagraph`) | Delta |
| :--- | ---: | ---: | ---: |
| **Window Duration** (`vllm_*`) | 3,189.3 ms | 1,582.6 ms | **-50.4% (2.02× faster)** |
| **GPU Busy %** *(merged streams)* | 49.9% | 99.1% | **+49.2 pp** |
| **GPU Idle Bubbles %** | 50.1% | 0.9% | **-49.2 pp** |
| **CUDA Kernel Launches** | 56,059 | 2,111 | **-96.2%** |
| **CUDA Graph Replays** | 0 | 156 | +156 |
| **Tensor Core Active (p50 / p95)** | 5% / 31% | 26% / 31% | +21 pp / 0 pp |
| **HBM DRAM Read BW (p50 / p95)** | 16% / 95% | 80% / 95% | **+64 pp / 0 pp** |
| **Diagnosis** | CPU launch-bound (`cudaLaunchKernel` bubbles) | HBM bandwidth-bound (healthy decode) | Fixed launch bottleneck |

---

## 3. Architecture & Data Pipeline

```mermaid
flowchart TD
    IN["Input: .sqlite or .nsys-rep + --nvtx"] -->|"cli.py: runs 1× (inspect) or 2× (diff)"| LOAD

    subgraph PerTrace["Per-Trace Extraction Pipeline"]
        LOAD["Trace Loader & Windowing (loader.py)<br/>Auto-exports .nsys-rep, opens SQLite RO, resolves NVTX window"]

        LOAD --> INT["Interval & Bubble Engine (intervals.py)<br/>Merges GPU streams → busy %, idle gaps, sync-stall overlap"]
        LOAD --> CLS["LLM Kernel Classifier (classifier.py)<br/>Regex-buckets kernels & memcpys into LLM phases"]
        LOAD --> HWM["HW Metrics Aggregator (hw_metrics.py)<br/>Resolves GPU_METRICS by name → p50/p95/mean"]

        INT --> IR["Normalized IR (models.py)<br/>TraceSummary (and TraceDiff)"]
        CLS --> IR
        HWM --> IR
    end

    IR --> DIAG["Diagnostics & Diff Engine (diagnostics.py)<br/>Single-trace bottleneck rules + base-vs-head deltas"]
    DIAG --> REND["Output Renderers (render.py)<br/>Formats Terminal, GitHub Markdown, JSON (+ optional SVG)"]
```

| Diagram Block | File | Role (`Input → Output`) |
| :--- | :--- | :--- |
| **CLI Entrypoint** *(entry arrow)* | `cli.py` | Parses `inspect` / `diff` flags (`--nvtx`, `--format`, `--max-bubble-delta-pct`), runs the pipeline once or twice, and enforces the CI exit code. |
| **Trace Loader & Windowing** | `loader.py` | `.nsys-rep` / `.sqlite` → read-only SQLite connection + `[t0, t1]` analysis window (`NVTX_EVENTS` or full GPU span); coordinates the 3 analyzers into a `TraceSummary`. |
| **Interval & Bubble Engine** | `intervals.py` | Raw GPU & runtime timestamps → merged per-GPU busy spans, exact idle gaps, and sync-on-idle overlap (`BubbleStats`). |
| **LLM Kernel Classifier** | `classifier.py` | Mangled CUDA kernel names & memcpy ops → time/count rollups per LLM category (GEMM, Attention, KV-Cache, Comms, etc.). |
| **HW Metrics Aggregator** | `hw_metrics.py` | `TARGET_INFO_GPU_METRICS` + `GPU_METRICS` → name-resolved p50/p95/mean stats for SM, Tensor Core, and HBM BW (gracefully optional). |
| **Normalized IR** | `models.py` | Shared dataclasses (`TraceSummary`, `TraceDiff`, `BubbleStats`, `CategoryBreakdown`, `HwMetricStats`) decoupling SQLite parsing from diagnostics & rendering. |
| **Diagnostics & Diff Engine** | `diagnostics.py` | One `TraceSummary` → bottleneck callouts; two `TraceSummary`s → `TraceDiff` with speedup, busy/idle pp deltas, and regression notes. |
| **Output Renderers** | `render.py` | `TraceSummary` / `TraceDiff` → Terminal table, PR-ready GitHub Markdown, or JSON (plus optional SVG stretch goal). |

---

## 4. Exact `nsys` SQLite Schema & The 4 Real Systems Pitfalls

Verified directly against your workspace traces (`trace_1b_decode.sqlite`, `trace_2_decode_eager.sqlite`):

| `nsys` Table | Columns Used | Role in `vllm-trace-diff` |
| :--- | :--- | :--- |
| `CUPTI_ACTIVITY_KIND_KERNEL` | `start, end, deviceId, streamId, shortName, demangledName, correlationId, graphNodeId` | Individual GPU kernel executions |
| `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` | `start, end, deviceId, streamId, correlationId, graphId, graphExecId` | Whole-graph CUDA Graph replays |
| `CUPTI_ACTIVITY_KIND_MEMCPY` | `start, end, deviceId, streamId, bytes, copyKind` + `ENUM_CUDA_MEMCPY_OPER` | H2D / D2H / D2D transfers (critical for KV-cache offload & weight sync!) |
| `CUPTI_ACTIVITY_KIND_RUNTIME` | `start, end, correlationId, nameId` + `StringIds` | CPU-side `cudaLaunchKernel`, `cudaGraphLaunch`, `cudaStreamSynchronize` |
| `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION` | `start, end, syncType, correlationId` | Explicit host/device blocking syncs |
| `NVTX_EVENTS` | `start, end, text, textId` | Scopes analysis to user/vLLM ranges (skipping warmup/init noise) |
| `TARGET_INFO_GPU_METRICS` + `GPU_METRICS` | `metricId, metricName`, `timestamp, value` | Hardware counters (Tensor Core %, DRAM Read/Write BW %, PCIe GB/s) |
| `TARGET_INFO_GPU` | `name` | Hardware banner (e.g., `NVIDIA A100-SXM4-40GB`) |

### The 4 Non-Trivial Correctness Details

1. **The CUDA Graph Blind Spot & Double-Count Trap:**
   * By default, `nsys` records CUDA Graph replays *only* in `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`, **not** in `CUPTI_ACTIVITY_KIND_KERNEL`. Naive parsers that only read `KERNEL` report ~98% false idle time on CUDA-graphed `vLLM` traces.
   * Conversely, if a user captures with `--cuda-graph-trace=node`, *both* tables are populated. **Fix:** Include `KERNEL` rows, and add `GRAPH_TRACE` intervals only when no `KERNEL` rows exist with `graphNodeId IS NOT NULL` (or let interval merging deduplicate overlapping `[start, end]` spans for busy %, while explicitly labeling graph replays in the breakdown).
2. **Multi-Stream Overlap (Never Sum Raw Durations for Busy %):**
   * Async KV-cache transfers (`MEMCPY` on a copy stream) and NCCL collectives overlap with compute kernels. Summing `SUM(end - start)` can exceed 100% of wall time.
   * **Fix:** Run a standard $O(N \log N)$ sweep-line interval merge per `deviceId` over all GPU intervals (`KERNEL ∪ GRAPH_TRACE ∪ MEMCPY`) clipped to `[t_start, t_end]` to get exact `gpu_busy_ns` and exact idle gap intervals `(gap_start, gap_end)`.
3. **Bubble Attribution (Why Was the GPU Idle? — Avoiding the Sync False Positive):**
   * In healthy CUDA-graphed `vLLM`, the CPU queues a 12 ms graph in ~50 µs and blocks in `cudaStreamSynchronize` for 80%+ of the window *while the GPU is 99% busy*. Measuring raw `sync_ms / window_ms` produces false positives.
   * **Fix:** Intersect `SYNCHRONIZATION` / `RUNTIME` events with **actual GPU idle gap intervals** (`> 20 µs`) to classify true idle time into:
     * **CPU Launch / Python Overhead:** High frequency of tiny gaps (`5–100 µs`) interleaved with `cudaLaunchKernel` calls.
     * **Host-Device Sync Stall:** Explicit `cudaStreamSynchronize` / `cudaDeviceSynchronize` / blocking `cudaMemcpy` overlapping **GPU idle time** (e.g., accidental `.item()` / `.cpu()` stall in the hot path).
     * **Unattributed / Scheduling Gap:** Inter-step host scheduling (`EngineCore` loop) or waiting on input.
4. **Unstable `GPU_METRICS.metricId` Across GPUs & Missing Counter Tables:**
   * `TARGET_INFO_GPU_METRICS` explicitly warns: *`metricId` is not assumed to be stable*. Always look up by substring/name (`Tensor Active`, `DRAM Read Bandwidth`, `SMs Active`, `PCIe RX Throughput [GB/s]`), and degrade cleanly when a trace was captured without `--gpu-metrics-devices=all` (e.g., inside non-root Docker containers).

---

## 5. LLM-Specific Kernel Taxonomy & Diagnostics

Regex/substring ruleset applied to `StringIds.value` (customizable via an optional YAML override for new models/kernels):

| Category | Representative `vLLM` Kernel Patterns (Verified on A100 + Hopper/Blackwell) |
| :--- | :--- |
| **GEMM / Linear** | `gemm`, `cutlass`, `cublas`, `nvjet`, `splitKreduce`, `marlin`, `machina`, `fp8_gemm` |
| **Attention** | `flash_fwd`, `flash_bwd`, `fmha`, `paged_attention`, `flashinfer`, `BatchDecode`, `BatchPrefill` |
| **KV-Cache Ops** | `reshape_and_cache`, `copy_blocks`, `swap_blocks`, `concat_and_cache` |
| **Norm / RoPE / Act** | `rms_norm`, `layer_norm`, `rotary_embedding`, `act_and_mul`, `silu`, `gelu`, `elementwise` |
| **Sampling / Logits** | `gumbel_sample`, `topk`, `topp`, `radixSort`, `softmax` |
| **Collective Comms** | `ncclDevKernel`, `cross_device_reduce`, `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all` |
| **CUDA Graph Replay** | Rows from `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` (opaque unless `--cuda-graph-trace=node`) |
| **Memcpy (H2D/D2H/D2D)** | `CUPTI_ACTIVITY_KIND_MEMCPY` grouped by `ENUM_CUDA_MEMCPY_OPER` + total MB transferred |

### Automated Bottleneck Rules (High-Signal Summary Line)

* **CPU-Launch Bound:** `gpu_idle_pct > 20%` and `launches_per_sec > 5,000` (suggests checking CUDA Graph coverage / eager fallback).
* **Sync-Stalled:** `sync_overlap_with_gpu_idle_pct > 10%` (flags accidental `.item()` / `.cpu()` host syncs that actually starve the GPU, without falsely flagging normal async graph waits).
* **Compute-Bound (Prefill-like):** `tensor_active_p50 > 65%` and `dram_read_p50 < 40%`.
* **HBM Bandwidth-Bound (Decode-like):** `dram_read_p50 > 65%` and `tensor_active_p50 < 40%`.
* **Comms-Bound (Multi-GPU TP/EP):** `nccl_time_pct > 20%`.

---

## 6. Language Choice & Scope Guardrails

### Language & Packaging Decision (Locked In: Python)
* **Python 3.10+ (`uv` / `pyproject.toml`, stdlib `sqlite3`, zero heavy deps, optional `rich`):** Fastest to ship in **1 weekend**, zero-friction `uvx` / `pipx run vllm-trace-diff` adoption inside the Python-heavy `vLLM` ecosystem, and trivially scriptable. SQLite executes heavy table scans in C anyway—a 100 MB trace analyzes in `< 1s`.
* **Input convenience:** Accepts `.sqlite` directly, or auto-exports `.nsys-rep` via `nsys export --type sqlite` (into a temp/cache file) when `nsys` is available on `PATH`. Supports `--nvtx` as well as `--base-nvtx` / `--head-nvtx` (including diffing two ranges inside the same trace file).

### Explicit Non-Goals (Keep It Tight!)
* **Not** a full GUI replacement for Nsight Systems (keep visual output to an optional compact SVG summary, not an interactive web app).
* **Not** an `ncu` (Nsight Compute) micro-kernel occupancy/roofline analyzer.
* **Not** a live profiler daemon—purely offline post-processing of `.sqlite` (with optional `--from-rep` convenience wrapper calling `nsys export`).
