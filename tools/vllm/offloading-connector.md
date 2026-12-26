# vLLM OffloadingConnector — A Visual Beginner's Guide

## What It Is

**OffloadingConnector** is vLLM's built-in spillover cache for KV cache blocks. Out of the box, its default backend (`CPUOffloadingSpec`) asynchronously copies KV cache blocks from **GPU HBM** into cheaper **CPU RAM** and loads them back into HBM when a matching prompt returns. *(Disk or external storage tiering is not enabled by default—it requires explicitly selecting a filesystem or tiering spec via `spec_name` in `kv_connector_extra_config`, such as `FSOffloadingSpec` or `TieringOffloadingSpec`.)*

Think of it like **Oracle's buffer cache**: GPU HBM is fast but small, and CPU RAM is the larger warm spillover tier right behind it (with external storage as an optional cold tier).

---

## Why It Exists

Every prompt an LLM receives goes through **prefill**—computing the projected **Key (`K`)** and **Value (`V`)** vectors for every token, per layer, per KV head (not the weight matrices `W_K`/`W_V`, and not the temporary attention score matrices).

Prefill is expensive. Once GPU HBM runs out of room, vanilla vLLM has to evict old KV blocks—so if a shared prompt prefix comes back later, or a running request gets preempted under heavy load, the GPU has to recompute those KV blocks from scratch.

OffloadingConnector solves both problems:
- **Shared prefixes:** Pull cached KV blocks from CPU RAM instead of recomputing prefill (much lower time-to-first-token and much higher throughput).
- **Preemptions:** Spill a preempted request's KV cache to CPU RAM instead of throwing it away.

*(Note: DeepSeek's **MLA** shrinks the same problem from the model side by compressing `K` and `V` into one small latent vector per token instead of storing separate `K` and `V` per head.)*

---

## How It Works in 3 Steps

### Step 1: Scheduler Metadata Lookup & Tiered Storage Flow

Before touching GPU memory, the **vLLM Scheduler on the CPU** runs a fast block-hash lookup:
- **HBM hit:** The KV blocks are already in GPU HBM—run directly with zero transfers.
- **CPU RAM hit (or cold storage hit if configured):** Schedule an asynchronous host-to-device load back into GPU HBM and skip recomputing prefill.
- **Cache miss:** Run prefill on the GPU, append each new token's `K` and `V` to HBM during decode, and asynchronously offload blocks to CPU RAM in the background.

![Scheduler metadata lookup and tiered KV flow](offloading-connector-images/01-three-tier-flow.png)

---

### Step 2: Two Copy Techniques — Hardware DMA vs. Custom Copy Kernel

Every NVIDIA GPU has two completely different ways to move bytes across the host–device interconnect between GPU HBM and pinned CPU RAM:

1. **Hardware DMA (`cudaMemcpyAsync`) — the dedicated freight elevator:** Uses dedicated GPU DMA copy engines separate from the compute cores. Like an Oracle background I/O process doing a large contiguous extent copy, it leaves foreground model math untouched—*as long as* each copy is a large contiguous chunk.
2. **Custom CUDA Copy Kernel — making math workers haul boxes:** Launches GPU threads on the **compute cores (SMs)** to copy 16-byte words over raw pointers in parallel. Faster on small scattered chunks, but steals compute cycles directly from active LLM inference.

![Dedicated DMA copy engine vs. GPU compute cores](offloading-connector-images/02-dma-vs-custom-kernel.png)

| Factor | Hardware DMA (`cudaMemcpyAsync`) | Custom CUDA copy kernel |
|---|---|---|
| **Hardware used** | Dedicated GPU copy engines | GPU compute cores (SMs) |
| **Small blocks** | Slow (high per-call overhead) | Faster (high thread parallelism) |
| **Large contiguous blocks** | Fast and consistent | Similar one-way, noisier variance |
| **Bi-directional speed (2 MB blocks, H100, aggregate across both directions)** | **83.4 GB/s** *(~50 GB/s single-direction)* | 68.5 GB/s *(~50 GB/s single-direction)* |
| **Interference with LLM math** | Minimal | High (**−6% throughput** vs. no offloading at 0% hit rate on `Llama-3.2-1B`) |
| **End-to-end throughput (`Llama-3.1-8B`)** | **Up to +32% faster** | Slower under concurrency |

---

### Step 3: Logical Block vs. Physical Layout (Uniform vs. Hybrid Models)

- **Logical block = 16 tokens:** Instead of managing memory one token at a time, vLLM groups **16 tokens** into one logical block (like an Oracle database block grouping rows).
- **Uniform vs. Hybrid models:** Most LLMs (Llama, Qwen, Mistral) are **uniform**—every transformer layer has the exact same KV shape. **Hybrid models** (mixing full attention with sliding-window or Mamba/SSM layers) have different cache shapes per layer and are not yet optimized for contiguous offloading.
- **Why 1 logical block was split into 64 physical fragments:** In the standard layout, each layer allocates its own separate memory pool (`× num_layers`), and attention backends often store `K` and `V` in separate buffers (`× 2`). Across common models, that produced physical fragments of `8–72 KB` (for a 32-layer model like `Llama-3.1-8B`, 1 logical block became `32 × 2 = 64` scattered `32 KB` pieces).
- **The contiguous block layout:** OffloadingConnector packs all layers' `K` and `V` for that 16-token block back-to-back into **one single contiguous run** (typically `0.5–2.5 MB` across common models; `2 MB` on `Llama-3.1-8B`), letting hardware DMA move the whole block in one shot.

![Fragmented 64x32KB layout vs. contiguous 1x2MB layout](offloading-connector-images/03-fragmented-vs-contiguous.png)

---

## Worked Numerical Example (`Llama-3.1-8B`, BF16)

Config: **32 layers**, **8 KV heads** (GQA), **`head_dim = 128`**, **2 bytes per value (BF16)**:

1. **1 token, 1 layer (`K` only):** `8 × 128 × 2 bytes = 2 KB`
2. **1 logical block (16 tokens), 1 layer (`K` only):** `16 × 2 KB = 32 KB` *(the old fragmented piece size)*
3. **All 32 layers × 2 (`K` and `V`) packed contiguously:** `64 × 32 KB = 2,048 KB = 2 MB` *(1 contiguous block)*
4. **1 single-direction DMA transfer (~50 GB/s on H100):** `2 MB ÷ 50 GB/s ≈ 40 µs` (`0.04 ms`) in a single hardware DMA call. *(Note: the 83.4 GB/s figure above is aggregate bi-directional throughput across simultaneous read + write.)*

![Worked example: 1 logical block (16 tokens) = 2 MB moved in ~40 us](offloading-connector-images/04-worked-example-2mb-block.png)

---

## Trade-Offs to Remember (from vLLM's H100 Benchmarks)

- **When cache hits happen:** Major wins—**2×–22× lower TTFT** on single requests and up to **9× higher concurrent throughput** (`Llama-3.1-8B`, H100).
- **At 0% cache hit rate (worst case):** Because offloading runs asynchronously, cache misses have **minimal effect on TTFT**. On the worst-case small-block model (`Llama-3.2-1B`, 0.5 MB blocks), a custom CUDA copy kernel loses **6% throughput** vs. no offloading, whereas hardware DMA beats the custom kernel by **~5.5%** at 0% hit rate (and up to **15%** at 80% hit rate).

---

## Quick Start (`vllm serve`)

*Version note: the simplified `--kv_offloading_backend` CLI requires **vLLM ≥ 0.14** (or `main`). On older releases (`0.11–0.13`), use `--kv-transfer-config` with `num_cpu_blocks`. Both commands below enable **CPU RAM offloading only**; disk tiering requires specifying `spec_name` in `kv_connector_extra_config`.*

```bash
# Simplified CLI (vLLM >= 0.14 / main)
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --kv_offloading_backend native \
  --kv_offloading_size 8

# Explicit connector config (vLLM 0.11–0.13 uses num_cpu_blocks; newer builds / main also accept cpu_bytes_to_use)
vllm serve Qwen/Qwen2.5-7B-Instruct --block-size 16 --async-scheduling \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"num_cpu_blocks": 10000}}'
```
