# Walking Through a vLLM 0.34 Startup Log

You start vLLM, a few hundred lines scroll by, and it is tempting to wait for the server to come up and ignore the rest. That log is a complete map of the run: which defaults the engine turned on, how the weights reached the GPU, which attention kernel it picked, how `torch.compile` and CUDA graphs were built, and how much of the card is left for the KV cache. This post walks through a real startup log from vLLM 0.34.0 serving Qwen2.5-7B-Instruct on a single GPU, then a short smoke benchmark that followed it. The phases are the same on a multi-GPU box; a later section covers what actually changes when tensor parallelism is greater than one.

I am writing this so I can come back to it a month from now, paste in a new log, and still know which lines to trust.

*Anand · November 26, 2026 · [Medium @analog76](https://medium.com/@analog76)*

## The setup

This was not a synthetic demo. It is the serve script from [`tools/vllm/aws-g5/`](../tools/vllm/aws-g5/README.md) on the same AWS g5 I use for day-to-day inference work, followed by the smoke path in [`tools/benchmark/`](../tools/benchmark/README.md).

| Item | Value |
| --- | --- |
| Hardware | AWS `g5.xlarge`, one NVIDIA A10G, 23028 MiB (~22.5 GiB) VRAM |
| Host RAM at load time | 12.09 GiB available |
| Model | `Qwen/Qwen2.5-7B-Instruct` in bfloat16 |
| vLLM | 0.34.0, V1 engine, `tensor_parallel_size=1` |
| Flags | `--host 127.0.0.1 --max-model-len 8192 --gpu-memory-utilization 0.9` |
| Workload after startup | smoke benchmark, chat mix, concurrency 1 then 4 |

The A10G is an Ampere card. That single fact will decide the attention backend later.

The long engine-config line in the raw log is thousands of characters. Below, each section quotes the lines that matter, with long dicts trimmed and marked `...`. Numbers are from this log, not from a different run.

## 1. Config, defaults, and a sampling override

```text
(APIServer pid=3559) INFO 11-26 22:01:31 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=3559) INFO 11-26 22:01:31 [startup.py:38]   █▄█▀ █     █     █     █  model   Qwen/Qwen2.5-7B-Instruct
(APIServer pid=3559) INFO 11-26 22:01:31 [startup.py:96] non-default args: {'model_tag': 'Qwen/Qwen2.5-7B-Instruct', 'host': '127.0.0.1', 'model': 'Qwen/Qwen2.5-7B-Instruct', 'max_model_len': 8192, 'gpu_memory_utilization': 0.9}
(APIServer pid=3559) INFO 11-26 22:01:31 [model.py:761] Resolved architecture: Qwen2ForCausalLM
(APIServer pid=3559) INFO 11-26 22:01:31 [model.py:2214] Using max model len 8192
```

A few lines later the engine prints the resolved config, including two defaults I did not pass on the command line, and the model's own sampling file overrides vLLM's neutrals:

```text
(EngineCore pid=3595) INFO 11-26 22:01:41 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='Qwen/Qwen2.5-7B-Instruct', ... dtype=torch.bfloat16, max_seq_len=8192, ... tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, ... disable_custom_all_reduce=False, ... served_model_name=Qwen/Qwen2.5-7B-Instruct, enable_prefix_caching=True, enable_chunked_prefill=True, ... compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, ... 'backend': 'inductor', ...
```

```text
Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.05, 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8}`. If this is not intended, please relaunch vLLM instance with `--generation-config vllm`.
```

**What it means.** `non-default args` is the short list of things I actually changed: the model, bind address, 8,192-token context, and 90% GPU memory cap. Everything else is a default. Two of those defaults matter for later numbers: prefix caching and chunked prefill are both on. Prefix caching keeps hashed KV blocks around so a later prompt that shares a prefix can skip that part of prefill. Chunked prefill lets a long prompt be split across steps so a decode batch is not stuck behind one huge prefill.

The architecture line confirms this checkpoint is a `Qwen2ForCausalLM`. The sampling warning is easy to miss. Qwen ships a `generation_config.json` with `temperature=0.7`, `top_p=0.8`, `top_k=20`, and `repetition_penalty=1.05`. vLLM 0.34 applies those as the server defaults unless you pass `--generation-config vllm`. A benchmark that assumes greedy or temperature 0 will not be greedy on this model until you override it.

**Why it matters.** If a later "random prompt" run shows a high prefix-cache hit rate, or if completions look more sampled than you expected, this section already told you why. Read `non-default args` first, then look for the two default flags and this warning.

## 2. Engine init on one GPU

```text
(EngineCore pid=3595) INFO 11-26 22:01:41 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: ... tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, decode_context_parallel_size=1, ... device_config=cuda, ... seed=0, ...
```

On a single GPU the rank assignment collapses to one worker. The same family of lines, on this install, looks like this:

```text
world_size=1 rank=0 local_rank=0 distributed_init_method=file:///tmp/vllm_dist_... backend=nccl
rank 0 in world size 1 is assigned as DP rank 0, PP rank 0, PCP rank 0, TP rank 0, ETP rank 0, EP rank N/A, EPLB rank N/A
```

**What it means.** vLLM 0.34 is running the V1 engine, not the older V0 path. The API server is pid 3559; the engine core is a child process, pid 3595. `world_size=1` means there is no tensor, pipeline, or data parallel group to join. NCCL is still named as the backend, but with one rank there is nothing to all-reduce. The long rank line is a checklist: DP, PP, TP, expert-parallel, and the rest are all rank 0 of a group of one.

**Why it matters.** If you later move this same model to two or four GPUs, these are the first lines that change. You should see `world_size` rise, TP ranks other than 0 appear, and the same messages repeat once per worker. On this log they confirm we are looking at a single-GPU serve.

## 3. Weight loading: the disk is the bottleneck

```text
Fetching 10 files: 100%|██████████| 10/10 [00:00<00:00, 1660.58it/s]
Filesystem type for checkpoints: XFS. Checkpoint size: 14.19 GiB. Available RAM: 12.09 GiB.
Auto-prefetch is disabled because the filesystem (XFS) is not a recognized network FS (NFS/Lustre) and the checkpoint size (14.19 GiB) exceeds 90% of available RAM (12.09 GiB).
Loading safetensors checkpoint shards: 100% Completed | 4/4
Loading weights took 115 seconds
Model loading took 14.29 GiB memory
```

**What it means.** The `Fetching 10 files` line finished in a fraction of a second. That is Hugging Face metadata, not the weights. The 14.19 GiB checkpoint was already on the instance's EBS volume under `~/.cache/huggingface`. vLLM still has to read those four safetensor shards from disk and copy them onto the GPU.

It would like to prefetch the shards into CPU RAM first, but two checks fail. The filesystem is XFS, which vLLM does not treat as a network filesystem (prefetch is aimed at NFS and Lustre, where a later read can be painfully slow). And 14.19 GiB is more than 90% of the 12.09 GiB of RAM this g5.xlarge had free, so a prefetch would risk an OOM on the host. Each of the four shards took about 29 seconds. The GPU then holds 14.29 GiB of weights, a little more than the on-disk size once frameworks pad and allocate.

**Why it matters.** A restart after `stop`/`start` of the instance does not re-download the model, but it does pay this disk-to-GPU cost every time. The next startup is faster only in the compile-cache sense (section 5), not in weight I/O. If you want this step to get quicker, the lever is a faster disk or enough host RAM to prefetch, not a different attention kernel.

## 4. Attention backend and the sampler

```text
Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
Using FlashAttention version 2
Using FlashInfer for top-p & top-k sampling.
```

**What it means.** vLLM considered four attention implementations and picked FlashAttention. The version line is the one people skip: it is FlashAttention 2, not 3. The A10G is Ampere (SM 80). FA3 is built for Hopper and newer, so this card cannot run it. That is expected, not a misconfiguration.

The sampler is a separate choice. This model’s `generation_config.json` turns on top-p and top-k, and vLLM is running those through FlashInfer rather than a generic PyTorch path.

**Why it matters.** Throughput comparisons across GPUs are not apples-to-apples if one box is on FA3 and the other is on FA2. When you paste a log, look at this pair of lines before you look at tokens per second. And because Qwen’s generation config is in effect, the FlashInfer top-p / top-k path is the one the smoke run actually used.

## 5. torch.compile and Inductor: one graph, many shapes

```text
[backbone] Starting torch.compile
[backbone] Using cache directory: /home/ec2-user/.cache/vllm/torch_compile_cache/.../rank_0_0/backbone for vLLM's torch.compile
[backbone] Dynamo bytecode transform time: 5.06 s
compile range (1, 2048)
dynamic_shapes: BACKED
evaluate_guards: False
[backbone] torch.compile took 14.92 s in total
```

**What it means.** There are two "graphs" in this startup, and they are not the same thing. This section is `torch.compile` through Inductor. Dynamo spent 5.06 seconds turning the model into FX bytecode. Inductor then compiled that into GPU kernels. The whole compile was 14.92 seconds, and the result is stored under `~/.cache/vllm/torch_compile_cache`. The next start on the same model and config can load that cache instead of compiling again. That cache is the "AOT" part: the compiled artifact lives on disk, ahead of the next process.

The important shape detail is `compile range (1, 2048)` with `dynamic_shapes: BACKED` and `evaluate_guards: False`. Inductor compiled the token dimension as a symbol, not as a constant. One compiled graph covers any token count from 1 through 2,048. vLLM also turns off the guard checks that would normally say "the shape changed, recompile." The model weights never change size. Only the activation tensor's token dimension does.

A new request, or a batch with a different token count, does not trigger a recompile here. If you have seen `torch.compile` recompile on every new shape, that was the default guard behavior of a bare `torch.compile(model)` — in training or in inference. vLLM avoids it by marking the token dimension dynamic from the first compile and skipping those guards.

In Java terms, Inductor is like a JIT compiling one generic method that takes `N` as a parameter, not a separate specialized method for `N=3`, `N=4`, `N=37`, and so on.

**Why it matters.** The 14.92 seconds is a first-boot tax, not a per-request tax. If a later start is still slow, check whether this cache directory was reused. If a log ever shows a long series of fresh compiles mid-serve, that is the thing to hunt; this log does not do that.

## 6. KV cache sizing: most of the card is already taken

After weights, compile, and a profiling pass, vLLM prints the memory budget and how many tokens fit in what is left.

| Item | GiB |
| --- | ---: |
| Usable GPU memory (free at startup) | 22.06 |
| Budget at `gpu_memory_utilization=0.9` | 19.85 |
| Weights plus non-torch overhead | 14.47 |
| Peak activations | 1.04 |
| CUDA graphs | 0.47 |
| **KV cache** | **3.77 (1,104 blocks)** |

```text
Available KV cache memory: 3.77 GiB
GPU KV cache size: 70,656 tokens, Maximum concurrency for 8,192 tokens per request: 8.62x
Replace gpu_memory_utilization config with `--kv-cache-memory=...`, or `--kv-cache-memory=6006681088` (5.59 GiB) to fully utilize gpu memory. Current kv cache memory in use is 3.77 GiB.
```

**What it means.** The A10G has about 22.5 GiB. vLLM saw 22.06 GiB free at startup and, because I set `--gpu-memory-utilization 0.9`, only 19.85 GiB of that is the budget. The 7B weights plus overhead already take 14.47 GiB. Peak activations and the CUDA-graph pool take another 1.51 GiB. What remains for the KV cache is 3.77 GiB.

That 3.77 GiB is carved into 1,104 blocks. vLLM 0.34 defaults to a block size of 64 tokens, and 1,104 × 64 = 70,656 tokens. Divide by the configured 8,192-token maximum request length and you get the 8.62× concurrency figure: at the worst case, every request using the full context, the cache holds a little more than eight of them. Real chat traffic is shorter, so you can run more than that; the 8.62× line is a ceiling at `max_model_len`, not a measured load.

vLLM also printed a hint: you could give the cache 5.59 GiB with `--kv-cache-memory=6006681088` if you wanted to spend the memory that the 0.9 cap is holding back. That flag sizes the cache directly, instead of as a fraction of the card.

This is the same problem as sizing Oracle's SGA buffer cache. The "database" (the weights) has to sit in memory. The buffer cache (the KV cache) gets whatever is left after the instance reservation. Raise the reservation, or shrink the working set, and the cache grows. There is no separate magic pool.

**Why it matters.** This is why an 8K-input summarization mix is tight on this box. The weights, not the cache policy, are the constraint. If KV usage in the periodic stats ever approaches 100%, or if you see preemptions, this table is the one to reopen. If you set `--kv-cache-memory`, the value is only valid on the same GPU with the same free memory at boot; otherwise drop it and let vLLM measure again.

## 7. CUDA graph capture: a menu of fixed sizes

```text
Capturing CUDA graphs (PIECEWISE): 51/51
Capturing CUDA graphs (FULL): 35/35
Graph capturing finished in 9 secs, took 0.47 GiB
```

The mode in this run is `FULL_AND_PIECEWISE`, which is the vLLM 0.34 default: full graphs for uniform decode batches, piecewise graphs for mixed prefill batches, with attention left outside the graph. Capture sizes follow the default pattern, capped at 512 tokens:

`[1, 2, 4] + range(8, 256, 8) + range(256, 512 + 1, 16)`

that is, 1, 2, 4, 8, 16, 24, …, 248, 256, 272, …, 512. There are 51 sizes in that list, which is why there are 51 piecewise graphs. Full decode graphs are a related but smaller menu, 35 of them here.

When a batch arrives, vLLM pads it up to the next size on the menu and replays that graph:

| Tokens in this step | What runs |
| --- | --- |
| 3 | Padded to 4, then the size-4 graph is replayed |
| 37 | Padded to 40, then the size-40 graph is replayed |
| 300 | Padded to 304, then the size-304 graph is replayed |
| 1,500 | Above 512, so no CUDA graph; the compiled code still runs, with no recompile |

**What it means.** A CUDA graph is not a compiled model. It is a recording of the exact GPU kernel launches for one exact size. Recording 86 graphs (51 + 35) took 9 seconds and 0.47 GiB, which matches the CUDA-graphs row in the memory table. After that, a decode step's many small kernel launches become a single replay.

The cost of padding is a few wasted slots in the batch. The win is largest in decode, where each step does very little work and launch overhead would otherwise dominate. Prefill and mixed batches use the piecewise graphs so attention can stay outside the recording.

In Java terms, this is a pool of pre-sized objects. You do not allocate a new one per request. You grab the next size up.

**Why it matters.** Startup time and that 0.47 GiB are the price of the decode-path speed you will see in the smoke run. If you ever need to reclaim memory, `--enforce-eager` skips this capture, at the cost of those replay wins. A batch larger than 512 tokens is not a failure; it just falls off the menu.

## 8. The server is up

Once capture finishes, Uvicorn is listening on `127.0.0.1:8000`. The routes I actually use from this box, and that showed up once the smoke client started talking to the server, are:

| Route | Role |
| --- | --- |
| `GET /health` | liveness check |
| `GET /v1/models` | served model name and `max_model_len` |
| `POST /v1/chat/completions` | chat API |
| `POST /v1/completions` | the completions API the benchmark client used |
| `POST /tokenize` | tokenize without generating |
| `GET /metrics` | Prometheus metrics; the smoke run hit this too |

**What it means.** The engine is done loading. From here, a `curl localhost:8000/v1/models` should return `Qwen/Qwen2.5-7B-Instruct` with `max_model_len` 8192. The benchmark client in this run posted to `/v1/completions` and scraped `/metrics`.

**Why it matters.** If chat or a bench client fails after this point, it is usually the client, the SSH tunnel, or the model name, not a half-started engine. Confirm `/v1/models` and `/health` before you debug throughput.

## 9. Reading the periodic stats line

During the smoke run the API server printed a status line every ten seconds. Here is a stretch from the concurrency-4 part of the run, quoted as it appeared:

```text
(APIServer pid=3559) INFO 11-26 22:26:25 [loggers.py:335] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 118.8 tokens/s, Running: 4 reqs, Waiting: 0 reqs, GPU KV cache usage: 8.0%, Prefix cache hit rate: 66.5%
(APIServer pid=3559) INFO 11-26 22:26:35 [loggers.py:335] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 118.4 tokens/s, Running: 4 reqs, Waiting: 0 reqs, GPU KV cache usage: 9.8%, Prefix cache hit rate: 66.5%
(APIServer pid=3559) INFO 11-26 22:26:45 [loggers.py:335] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 118.0 tokens/s, Running: 4 reqs, Waiting: 0 reqs, GPU KV cache usage: 11.6%, Prefix cache hit rate: 66.5%
INFO:     127.0.0.1:44154 - "POST /v1/completions HTTP/1.1" 200 OK
INFO:     127.0.0.1:57160 - "POST /v1/completions HTTP/1.1" 200 OK
INFO:     127.0.0.1:57172 - "POST /v1/completions HTTP/1.1" 200 OK
INFO:     127.0.0.1:57182 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=3559) INFO 11-26 22:26:55 [loggers.py:335] Engine 000: Avg prompt throughput: 409.6 tokens/s, Avg generation throughput: 108.3 tokens/s, Running: 4 reqs, Waiting: 0 reqs, GPU KV cache usage: 7.3%, Prefix cache hit rate: 58.3%
(APIServer pid=3559) INFO 11-26 22:27:25 [loggers.py:335] Engine 000: Avg prompt throughput: 409.6 tokens/s, Avg generation throughput: 107.1 tokens/s, Running: 4 reqs, Waiting: 0 reqs, GPU KV cache usage: 6.2%, Prefix cache hit rate: 51.9%
(APIServer pid=3559) INFO 11-26 22:27:45 [loggers.py:335] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 118.4 tokens/s, Running: 4 reqs, Waiting: 0 reqs, GPU KV cache usage: 9.8%, Prefix cache hit rate: 51.9%
(APIServer pid=3559) INFO 11-26 22:28:05 [loggers.py:335] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 32.6 tokens/s, Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 51.9%
(APIServer pid=3559) INFO 11-26 22:28:15 [loggers.py:335] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 51.9%
```

Each field has a job:

| Field | What it is telling you |
| --- | --- |
| Avg prompt throughput | Prefill tokens per second. It spikes when a new batch of prompts arrives, then drops to 0.0 during pure decode. The 409.6 tokens/s blips above are four new prompts being prefilled together. |
| Avg generation throughput | Decode tokens per second, the number people usually mean by "tok/s". |
| Running / Waiting | Requests in the scheduler now, and requests queued behind them. Waiting stayed 0, so nothing was backed up. |
| GPU KV cache usage | Share of the 3.77 GiB / 1,104-block cache that is live. It peaked at 11.6% in this stretch. |
| Prefix cache hit rate | Fraction of KV-block lookups that hit a prefix already in memory. |

**What it means.** At one request, generation throughput in this same smoke run was about 30.5 tokens/s. At four requests it held around 118 tokens/s — almost a 4× increase. That is continuous batching doing what it is supposed to do. Decode is memory-bound: the GPU is streaming weights and KV for a small amount of math. Adding more sequences to the same step reuses those weight loads, so the extra requests are almost free until you run out of cache or become compute-bound.

KV usage peaking at about 11.6% means there was plenty of headroom and no need to preempt. After the last replies finished, Running dropped to 0, KV usage returned to 0.0%, and generation throughput drained to 0. The prefix hit rate did not reset, because that is a cumulative (or recently averaged) counter, not a live occupancy.

The prefix hit rate itself sat in the 40–70% range over the smoke run; the lines above show 66.5% sliding down to 51.9% as new, less shared prompts arrived. That is surprising if you think of the benchmark as "random tokens, so no shared prefix." A hit rate that high usually means the prompts share a beginning — a fixed template the random dataset adds, or the same smoke prompts being reused — not that two unrelated random strings collided. I have not verified the dataset prefix in this run, so I am treating that as the likely explanation, not a measured one. A clean baseline would be a pass with prefix caching turned off.

**Why it matters.** One stats line tells you whether you are in prefill or decode, whether the scheduler is queuing, whether the KV cache is close to full, and whether prefix reuse is quietly inflating throughput. The 1-versus-4 comparison is the simplest proof that continuous batching is on. If you publish bench numbers from this setup, say so, and say whether prefix caching was on.

## Single GPU vs multiple GPUs

Everything above is from one GPU: `world_size=1`, `tensor_parallel_size=1`. The phases do not change when you add GPUs. The same log still starts with config, then engine init, weight load, backend selection, compile, KV sizing, CUDA graphs, and the stats line. What changes is how those phases fan out.

**What stays standard.** Prefix caching and chunked prefill still default on. `generation_config.json` still overrides sampling. FlashAttention vs FlashInfer is still a hardware and kernel choice. `torch.compile` still compiles a dynamic token dimension and still caches under `~/.cache/vllm/torch_compile_cache`, with a per-rank subdirectory (`rank_0_0`, `rank_1_0`, …). CUDA graphs are still captured at fixed sizes and padded to fit. The KV cache is still "whatever is left after weights, activations, and graphs." The stats line has the same fields.

**What changes when `tensor_parallel_size` is greater than 1.**

- **Ranks and processes.** `world_size` becomes the product of the parallel groups, usually the GPU count for a pure TP serve. You will see `rank 0`, `rank 1`, … and a line that assigns each process a TP rank. Worker logs are tagged `Worker_TP0`, `Worker_TP1`, and so on. Attention backend, compile, and CUDA graph capture messages repeat once per rank.
- **NCCL and custom all-reduce.** With more than one rank, NCCL actually initializes a communicator. vLLM's custom all-reduce (left enabled in this log as `disable_custom_all_reduce=False`) is used for the small residual reductions that TP needs. During graph capture you may also see ranks register CUDA-graph addresses for that all-reduce. On one GPU this path is idle.
- **Weights and KV cache.** Tensor parallelism shards each layer's weights across the GPUs, so per-GPU weight memory drops by roughly the TP size. On this model, 14.29 GiB of weights would become something like 7.1 GiB per GPU at TP=2, and the KV cache on each card grows by the space that frees up. The KV tensor is sharded too: each rank stores its share of the KV heads, so bytes per token per GPU also fall, which further increases how many tokens fit.
- **KV heads cap a clean TP split.** Qwen2.5-7B-Instruct uses grouped-query attention. The Hugging Face `config.json` sets `num_attention_heads` to 28 and `num_key_value_heads` to 4, with `hidden_size` 3584, so each head is 128 elements wide. Tensor parallel splits those KV heads across ranks. For a clean split, TP must divide 4, so the natural sizes are 1, 2, or 4. TP=8 would not divide the four KV heads evenly. (28 query heads would allow other divisors, but the KV heads are the tighter constraint.)
- **CUDA graphs per rank.** Each rank captures its own 51 piecewise and 35 full graphs (or whatever the menu is on that run). Capture time and the 0.47 GiB-scale pool happen on every GPU, not just once.
- **The executor.** On a single node, vLLM's default distributed runtime is native Python multiprocessing (`--distributed-executor-backend mp`). For multi-node serves it defaults to Ray (`--distributed-executor-backend ray`). You only need to set this yourself if you want to override those defaults. Pipeline parallelism is the other axis if the model no longer fits on one node: `--tensor-parallel-size` for GPUs per node, `--pipeline-parallel-size` for the number of nodes, as in the [vLLM parallelism guide](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/).

If the 7B model already fits on one A10G, adding GPUs is optional. You would do it to shrink per-GPU weight memory, grow the KV cache, and raise concurrency, not because the model cannot load.

## Cheat sheet

| Log keyword | What to check |
| --- | --- |
| `non-default args` | What you actually changed; everything else is a default |
| `enable_prefix_caching` / `enable_chunked_prefill` | Both default on in 0.34; they affect bench numbers |
| `generation_config.json` / `overridden` | Qwen's temperature 0.7, top-p, top-k, repetition penalty are now the server defaults |
| `world_size` / `TP rank` | 1 means a single GPU; greater than 1 should match `--tensor-parallel-size` |
| `Checkpoint size` / `Available RAM` / `Auto-prefetch` | Why weight load is slow; disk vs host RAM, not the GPU |
| `Model loading took` | Weight memory on the GPU (14.29 GiB here) |
| `FLASH_ATTN` / `FlashAttention version` | FA2 on Ampere (A10G); FA3 needs Hopper or newer |
| `FlashInfer for top-p` | Sampler path; relevant because this model's generation config enables top-p and top-k |
| `Dynamo bytecode` / `torch.compile took` | First-boot compile cost; should be cached under `~/.cache/vllm/torch_compile_cache` next time |
| `compile range` / `evaluate_guards` | A new token count should not recompile |
| `Available KV cache memory` / `GPU KV cache size` / `Maximum concurrency` | The real capacity of the serve; 3.77 GiB, 70,656 tokens, 8.62× at 8,192 here |
| `--kv-cache-memory=` | Optional explicit cache size; 6006681088 bytes would raise this run to 5.59 GiB |
| `Capturing CUDA graphs` / `Graph capturing finished` | 51 piecewise + 35 full, 9 s, 0.47 GiB; mode is `FULL_AND_PIECEWISE` |
| `/health`, `/v1/models`, `/metrics` | Server is accepting traffic |
| `Avg prompt throughput` | Prefill in progress when this is non-zero |
| `Avg generation throughput` | Decode tok/s; compare concurrency 1 vs 4 to see continuous batching |
| `Running` / `Waiting` | Scheduler backlog if Waiting is not 0 |
| `GPU KV cache usage` | Headroom vs the 3.77 GiB pool; this smoke run peaked at 11.6% |
| `Prefix cache hit rate` | High values on "random" prompts usually mean a shared template, not a bug |

## Closing

A vLLM startup log looks noisy until you read it in order. The banner and `non-default args` tell you the version, the model, and the few flags you set. The engine-init line tells you the V1 engine is up and that prefix caching and chunked prefill are on. Weight loading tells you whether the disk or the network is the delay. The backend lines tell you FA2 vs FA3. `torch.compile` tells you the first-boot tax and that shapes will not recompile. The memory table tells you the only number that really limits this 7B serve on a 24 GB card: 3.77 GiB of KV cache. CUDA graphs tell you why decode can stay fast. The periodic stats line tells you whether the smoke run is prefilling, decoding, hitting the cache, or sitting idle.

Those sections are standard. This particular log is a one-GPU log. Add GPUs and the same story repeats per rank, with NCCL, sharded weights, and a larger KV cache — as long as the parallel size divides the model's four KV heads cleanly.

The next useful experiment on this box is a full benchmark sweep, and one pass with prefix caching turned off, so the 40–70% hit rate in the smoke run does not quietly inflate the numbers.

