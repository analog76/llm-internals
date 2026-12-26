# SGLang deployment on a rented CUDA GPU

**For:** Anand (readable a month later)
**Updated:** November 26, 2026 (America/Los_Angeles)
**What this is:** a step-by-step guide to bring up SGLang the same way you already brought up vLLM, then check that it answers, and know what the logs and `/metrics` are telling you. The matching benchmark scripts live in [vllm-benchmark.md](./vllm-benchmark.md) and [bench/](./bench/).

Flags and entrypoints were checked against [SGLang Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments), [Quickstart](https://docs.sglang.io/docs/get-started/quickstart), [Installation](https://docs.sglang.io/docs/get-started/install), and `python/sglang/launch_server.py` on GitHub `main`, on 26 Nov 2026. Always confirm with `sglang serve --help` (or `python3 -m sglang.launch_server --help`) for the version you actually installed.

**Default model in this doc:** `meta-llama/Llama-3.1-8B-Instruct`, the same pin as section 7 of the study guide. Override `MODEL` if the copy you already serve with vLLM is a different 8B instruct model. This model is gated on Hugging Face; you need an account that has been granted access, plus a token.

---

## Contents

1. [What you already have, and what changes](#1-what-you-already-have-and-what-changes)
2. [Do not run both engines on one GPU at once](#2-do-not-run-both-engines-on-one-gpu-at-once)
3. [CUDA and driver check](#3-cuda-and-driver-check)
4. [Hugging Face token](#4-hugging-face-token)
5. [Install: official Docker image](#5-install-official-docker-image)
6. [Install: pip / uv](#6-install-pip--uv)
7. [Entrypoint: `sglang serve` vs `python -m sglang.launch_server`](#7-entrypoint-sglang-serve-vs-python---m-sglanglaunch_server)
8. [Start the server](#8-start-the-server)
9. [Health check and a first curl](#9-health-check-and-a-first-curl)
10. [How to read the logs](#10-how-to-read-the-logs)
11. [How to read `/metrics`](#11-how-to-read-metrics)
12. [vLLM flag → SGLang flag](#12-vllm-flag--sglang-flag)
13. [Common errors](#13-common-errors)
14. [Prefix cache on vs off](#14-prefix-cache-on-vs-off)
15. [What to do next](#15-what-to-do-next)

---

## 1. What you already have, and what changes

You already have a vLLM server on a rented CUDA GPU, bound to `127.0.0.1:8000` and reached through an SSH tunnel (see [vllm-scripts/RUNBOOK.md](../vllm-scripts/RUNBOOK.md)). SGLang is a second engine, not a plugin inside vLLM.

| Piece | vLLM (what you have) | SGLang (this doc) |
| --- | --- | --- |
| Default HTTP port | 8000 | **30000** |
| Recommended start command | `vllm serve MODEL ...` | `sglang serve --model-path MODEL ...` |
| Install | your existing `~/vllm-env` | a **separate** venv, or the `lmsysorg/sglang` Docker image |
| Prefix cache | vLLM V1: on by default; `--disable-prefix-caching` to turn off | Radix cache: on by default; `--disable-radix-cache` to turn off |
| Bind address | `127.0.0.1` (reach it via SSH tunnel) | same recommendation: `127.0.0.1` |

Keep the two Python environments apart. SGLang and vLLM pin different versions of PyTorch and of FlashInfer, and installing both into one venv is a reliable way to break the vLLM install you already have.

If you SSH-tunnel from your Mac, add a second local forward for 30000:

```
LocalForward 8000 localhost:8000
LocalForward 30000 localhost:30000
```

---

## 2. Do not run both engines on one GPU at once

An 8B model in BF16 is already about 16 GB of weights. One 24 GB card (for example an A10G) has room for one engine plus its KV cache, not two.

**Preferred:** stop vLLM, start SGLang, measure, stop SGLang, start vLLM again. Sequential is the fair comparison anyway: section 7 of the study guide wants the same GPU, uncontended.

**If you really must co-locate** (not recommended, and often just OOMs): drop both memory fractions, for example vLLM `--gpu-memory-utilization 0.40` and SGLang `--mem-fraction-static 0.40`, and keep context length short. Even then, two 8B copies will not fit on 24 GB. This is only plausible on a 40 GB or 80 GB card, and the numbers will not match a production single-engine run.

Java analogy: this is two JVMs on one machine, each asking for a large `-Xmx`. They do not share a heap. Give one of them the machine, or give each a smaller heap and accept that they will do less work.

---

## 3. CUDA and driver check

On the GPU box:

```bash
nvidia-smi
python3 --version    # 3.11+ if you install with pip/uv
```

Current SGLang *latest* wheels and the `lmsysorg/sglang:latest` image ship a **CUDA 13** userspace and want a CUDA 13-compatible NVIDIA driver. CUDA 12 images and wheels were retired; **`lmsysorg/sglang:v0.5.19-cu129` is the last CUDA 12 tag**, and SGLang 0.5.19 is the last release with a CUDA 12 lane.

If `nvidia-smi` shows a driver that cannot run CUDA 13 userspace, use the `v0.5.19-cu129` image (or an older pin) rather than fighting `latest`. If you are unsure, Docker is the easier path: the image brings its own CUDA libraries, and you only need a new enough driver.

---

## 4. Hugging Face token

`meta-llama/Llama-3.1-8B-Instruct` is gated. Create a token at huggingface.co, accept the model license, then on the GPU box:

```bash
export HF_TOKEN=hf_your_token_here
# optional, persists the login in ~/.cache/huggingface
huggingface-cli login --token "$HF_TOKEN"
```

If you already downloaded the weights for vLLM, reuse the same cache directory (`~/.cache/huggingface` or whatever you mounted). You do not need to download the model twice.

Never put the token in a script that you commit. Export it in the shell, or pass it into Docker with `--env HF_TOKEN`.

---

## 5. Install: official Docker image

This is the path I would use on a rental box. The image already has Python, SGLang, and FlashInfer.

```bash
docker pull lmsysorg/sglang:latest
# or, if you need the last CUDA 12 image:
# docker pull lmsysorg/sglang:v0.5.19-cu129
```

For a reproducible run, prefer a dated or versioned tag from Docker Hub over `latest`.

```bash
export HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
export MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
mkdir -p "$HF_CACHE_DIR"

docker run --rm --gpus all \
  --shm-size 32g \
  --ipc=host \
  -p 127.0.0.1:30000:30000 \
  -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
  --env HF_TOKEN \
  lmsysorg/sglang:latest \
  sglang serve --model-path "$MODEL" \
    --host 0.0.0.0 --port 30000 \
    --mem-fraction-static 0.85 \
    --context-length 16384 \
    --enable-metrics
```

Notes on those Docker flags:

| Flag | Why it is there |
| --- | --- |
| `--shm-size 32g` and `--ipc=host` | tensor-parallel and scheduler processes talk through shared memory. The default Docker `/dev/shm` is 64 MB and will crash. Official docs call this out. |
| `-p 127.0.0.1:30000:30000` | publish only on loopback on the host. Inside the container the process still listens on `0.0.0.0:30000`, which is fine: only the host's loopback is mapped. |
| `-v "$HF_CACHE_DIR:..."` | reuse weights you already downloaded for vLLM. |
| `--env HF_TOKEN` | pass the token from your host environment into the container. |

Wait until the log prints `The server is fired up and ready to roll!`

---

## 6. Install: pip / uv

Official docs recommend **uv**, Python 3.11+, and a CUDA 13 environment. Do this in a **new** venv, not `~/vllm-env`.

```bash
pip install --upgrade pip
pip install uv

uv venv --python 3.12 ~/sglang-env
source ~/sglang-env/bin/activate

# --prerelease=allow is required on uv older than 0.12.0 because some
# SGLang dependencies only publish pre-releases. On newer uv it is a no-op.
uv pip install --prerelease=allow sglang
```

If install fails with `OSError: CUDA_HOME environment variable is not set`:

```bash
export CUDA_HOME=/usr/local/cuda      # or /usr/local/cuda-VERSION
```

The docs also say: if that still fails, install FlashInfer first, then retry the SGLang install.

From-source (only if you need a pin the wheel does not provide):

```bash
git clone -b v0.5.23 https://github.com/sgl-project/sglang.git
cd sglang
pip install -e "python"
```

Use a tag that actually exists at the time you clone; `v0.5.23` is the example from the install page on 26 Nov 2026.

---

## 7. Entrypoint: `sglang serve` vs `python -m sglang.launch_server`

**Current recommended entrypoint: `sglang serve`.**

`python -m sglang.launch_server` still works, and the flags are the same, but the module itself warns that `sglang serve` is the recommended entrypoint.

All three of these are valid and equivalent for the model path:

```bash
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct --host 127.0.0.1 --port 30000
sglang serve --model        meta-llama/Llama-3.1-8B-Instruct --host 127.0.0.1 --port 30000
sglang serve                meta-llama/Llama-3.1-8B-Instruct --host 127.0.0.1 --port 30000
```

`--model` is documented as an alias of `--model-path`. The positional form is what the Quickstart uses (`sglang serve MODEL_PATH ...`).

The older form, still accepted:

```bash
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct \
  --host 127.0.0.1 --port 30000
```

`--host` defaults to `127.0.0.1`. Official examples sometimes use `0.0.0.0`. If you bind to `0.0.0.0` or publish the port beyond a trusted network, set `--api-key`; without it, anyone who can reach the port can send requests.

---

## 8. Start the server

A command that matches the study-guide model and leaves enough context for the 8K-in or 8K-out benchmark mixes (those need at least 1024 + 8192 tokens of context, so 16384 is a safe ceiling; lower it if you OOM):

```bash
source ~/sglang-env/bin/activate   # skip if you are inside the Docker image

export MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"

sglang serve --model-path "$MODEL" \
  --host 127.0.0.1 \
  --port 30000 \
  --tp 1 \
  --mem-fraction-static 0.85 \
  --context-length 16384 \
  --enable-metrics
```

Key flags, in plain words:

| Flag | Default (docs, 26 Nov 2026) | What it does |
| --- | --- | --- |
| `--model-path` / `--model` | required | Local folder or Hugging Face repo id. |
| `--host` | `127.0.0.1` | Bind address. |
| `--port` | `30000` | HTTP port. |
| `--tp` / `--tp-size` / `--tensor-parallel-size` | `1` | Split the model across this many GPUs. Official examples use `--tp 2`. Use `1` on a single card. |
| `--mem-fraction-static` | auto, often ~0.88 if GPU memory cannot be detected | Fraction of GPU memory reserved for **weights + KV cache pool**. Lower it if you OOM. This is the SGLang cousin of vLLM's `--gpu-memory-utilization`. Java analogy: it is your `-Xmx` for the "program" (weights) plus the "buffer cache" (KV pool). The rest of the GPU is left for CUDA graphs and activations. |
| `--context-length` | the model's `config.json` (131072 for Llama 3.1 8B) | Cap on the context the server will accept. Capping this (for example at 16384) saves KV memory on a 24 GB card. Must be at least input + output for your longest bench mix. |
| `--disable-radix-cache` | off (radix cache is **on**) | Turn off prefix caching. Use this for the "cache off" half of the comparison. |
| `--enable-metrics` | off | Expose Prometheus metrics at `/metrics`. Turn this on. |

Optional, if a long prefill OOMs: `--chunked-prefill-size 4096`.

A tmux pattern that matches your vLLM serve script:

```bash
mkdir -p "$HOME/sglang-logs"
LOG="$HOME/sglang-logs/serve-$(date +%Y%m%d-%H%M%S).log"
tmux new-session -d -s sglang "source ~/sglang-env/bin/activate && \
  sglang serve --model-path $MODEL --host 127.0.0.1 --port 30000 \
  --mem-fraction-static 0.85 --context-length 16384 --enable-metrics \
  2>&1 | tee $LOG"
# attach: tmux attach -t sglang
```

Before you start SGLang, stop vLLM if it is using the same GPU (`tmux kill-session -t vllm`, or however you launched it).

---

## 9. Health check and a first curl

SGLang's native health endpoints ([Native APIs](https://docs.sglang.io/docs/basic_usage/native_api)):

| Endpoint | Meaning |
| --- | --- |
| `GET /health` | Process is up. |
| `GET /health_generate` | Server can actually produce one token. |
| `GET /ready` | 200 when the server accepts new requests; 503 while starting, paused, unhealthy, or shutting down. |
| `GET /v1/models` | OpenAI-compatible model list. Useful once the server is ready. |

```bash
curl -sf http://127.0.0.1:30000/health && echo OK
curl -sf http://127.0.0.1:30000/ready && echo READY
curl -s  http://127.0.0.1:30000/v1/models
```

A chat request, same shape you already use against vLLM, just a different port. Use the same model id you passed to `--model-path`:

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [
      {"role": "user", "content": "What is the capital of France?"}
    ],
    "max_tokens": 64,
    "temperature": 0
  }'
```

You should see `choices[0].message.content` mention Paris. That is enough to say the deploy worked. Then go to the benchmark doc.

---

## 10. How to read the logs

Two moments matter.

**At startup**, just before the ready line, you get a capacity summary that looks like this (numbers are from the official hyperparameter-tuning page, not from your GPU):

```text
max_total_num_tokens=665690, chunked_prefill_size=8192, max_prefill_tokens=16384,
max_running_requests=4096, context_len=65536, available_gpu_mem=13.50 GB
```

`available_gpu_mem` is the headroom left after weights and the KV pool. The docs say about 5–8 GB is a healthy reserve for activations and CUDA graphs. Much more than that means you can raise `--mem-fraction-static` a little; much less means you should lower it or you will OOM under load.

Then: `The server is fired up and ready to roll!`

**During decode**, a periodic line (this example is also from the official docs, not a measurement of yours):

```text
Decode batch. #running-req: 233, #token: 370959, token usage: 0.82,
cuda graph: True, gen throughput (token/s): 4594.01, #queue-req: 317
```

What each field means:

| Field in the log | Plain meaning | Java / DB analogy |
| --- | --- | --- |
| `#running-req` | Requests the scheduler is decoding right now (the current continuous batch) | Active threads in a pool |
| `#queue-req` | Requests waiting to be admitted | The work queue in front of the pool |
| `#token` | Tokens currently occupying the KV pool | Rows currently pinned in the buffer cache |
| `token usage` | Fraction of the KV pool in use (0 to 1). Above about 0.9 is "the cache is well used." Frequent "KV cache pool is full. Retract requests." means you are oversubscribed. | Buffer-cache hit occupancy |
| `gen throughput (token/s)` | Decode tokens per second for the whole server in this window | Throughput of the pool, not of one request |
| `cuda graph` | Whether this decode step used a captured CUDA graph | A prepared plan vs an ad-hoc execution |

`#queue-req: 0` all the time during a bench usually means the client is not feeding the server fast enough (or concurrency is 1). A large `#queue-req` with low `token usage` can mean the scheduler is being conservative (`--schedule-conservativeness`).

The radix / prefix cache hit rate is easier to read from `/metrics` (`sglang:cache_hit_rate`) than from this line.

---

## 11. How to read `/metrics`

You only get this endpoint if you started the server with `--enable-metrics`.

```bash
curl -s http://127.0.0.1:30000/metrics | head
```

Useful gauges and counters, from the [Production Metrics](https://docs.sglang.io/docs/references/production_metrics) page (the numeric examples there are illustrative, not yours):

| Metric | What it tells you |
| --- | --- |
| `sglang:token_usage` | KV-cache utilization, same idea as `token usage` in the log. |
| `sglang:cache_hit_rate` | Radix / prefix cache hit rate. Near zero on random-token benches (those prompts do not share prefixes). Should rise on a shared-prefix workload. |
| `sglang:num_running_reqs` | Same idea as `#running-req`. |
| `sglang:num_queue_reqs` | Same idea as `#queue-req`. |
| `sglang:num_used_tokens` | Tokens currently in the KV pool. |
| `sglang:gen_throughput` | Generate throughput, token/s. |
| `sglang:prompt_tokens_total` / `sglang:generation_tokens_total` | Counters: prefill and decode tokens processed since start. |
| `sglang:time_to_first_token_seconds` | Histogram of TTFT. |

Java analogy: `/metrics` is the JMX endpoint. The decode log line is `System.out` from the thread pool. Use both: the log when you are watching a run, `/metrics` when you want to graph it.

---

## 12. vLLM flag → SGLang flag

You already know the vLLM names. Here is the side-by-side. Confirm both columns with `--help` on the versions you have installed; defaults move.

| Purpose | vLLM | SGLang |
| --- | --- | --- |
| Start the server | `vllm serve MODEL ...` | `sglang serve --model-path MODEL ...` (recommended). `python -m sglang.launch_server` still works. |
| Model | positional `MODEL`, or the first id from `/v1/models` | `--model-path` / `--model`, or positional with `sglang serve` |
| Host | `--host` (your runbook uses `127.0.0.1`) | `--host` (default `127.0.0.1`) |
| Port | `--port` (default 8000) | `--port` (default **30000**) |
| Tensor parallel | `--tensor-parallel-size` / `--tp` | `--tp` / `--tp-size` / `--tensor-parallel-size` |
| GPU memory fraction | `--gpu-memory-utilization` (your serve script uses `0.90`; check your version's default) | `--mem-fraction-static` (auto; docs often show 0.85 or 0.7 when tuning) |
| Max context | `--max-model-len` | `--context-length` |
| Prefix / radix cache **on** | Current vLLM V1: on by default. Older docs and the study guide show `--enable-prefix-caching`, which is still the explicit "on" switch. | On by default. Nothing to add. |
| Prefix / radix cache **off** | `--disable-prefix-caching` | `--disable-radix-cache` |
| Prometheus `/metrics` | typically on by default at `/metrics` | **opt-in:** `--enable-metrics` |
| Chunk long prefills | `--enable-chunked-prefill` / `--max-num-batched-tokens` (names vary by version) | `--chunked-prefill-size` (lower it if prefill OOMs) |
| Attention kernel fallback | depends on version | `--attention-backend triton --sampling-backend pytorch` if FlashInfer misbehaves |
| API key | `--api-key` | `--api-key` (recommended if you bind to `0.0.0.0`) |

Chat and completions URLs are the same shape on both engines:

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `GET  /v1/models`
- `GET  /metrics` (SGLang: only with `--enable-metrics`)

---

## 13. Common errors

### Out of memory (CUDA OOM)

Lower `--mem-fraction-static` (try `0.8`, then `0.7`). If it happens on a long prompt, also lower `--chunked-prefill-size` to `4096` or `2048`. If it happens during decode, lower `--context-length` or `--max-running-requests`. Stop the other engine if it is still holding the GPU.

On a 24 GB card, an 8B BF16 model leaves only a few GB for KV. High concurrency plus 8K sequences will fill that pool; start with a short context and a modest `--mem-fraction-static`, then raise them.

### Port already in use

```bash
ss -ltnp | grep 30000 || lsof -iTCP:30000 -sTCP:LISTEN
```

Pick another `--port`, or stop the process that owns 30000. Do not point the bench at the wrong engine.

### FlashInfer / CUDA mismatch

FlashInfer is the default attention backend and only supports SM75 and newer (T4, A10, A100, L4, L40S, H100, …). If you see FlashInfer compile errors, a kernel mismatch, or a crash on those GPUs, official troubleshooting is:

```bash
sglang serve --model-path "$MODEL" \
  --attention-backend triton --sampling-backend pytorch \
  --host 127.0.0.1 --port 30000 --enable-metrics
```

To force a clean FlashInfer reinstall (from the install page):

```bash
pip3 install --upgrade flashinfer-python --force-reinstall --no-deps
rm -rf ~/.cache/flashinfer
```

A CUDA 13 wheel on a CUDA 12-only driver, or the other way around, shows up the same way. Match the image or wheel to the driver (section 3).

### Gated model / 401 / "cannot access"

The Hugging Face token is missing, expired, or the account has not accepted the Llama license. Re-export `HF_TOKEN` and confirm you can see the model page while logged in. If vLLM already has the weights in the cache, mount or reuse that cache and you will not need a fresh download.

### Docker `/dev/shm` or "bus error"

You forgot `--shm-size 32g` or `--ipc=host`. Add both and restart the container.

### `CUDA_HOME` during pip/uv install

`export CUDA_HOME=/usr/local/cuda` (or the versioned path) and retry.

### Server never becomes ready

First load downloads several GB of weights. Watch the log. If it sits there after the download, scroll back for an OOM, a FlashInfer compile, or a tokenizer error. `GET /ready` returns 503 until it is actually ready.

---

## 14. Prefix cache on vs off

For the study-guide comparison:

```bash
# cache ON (default) — this is the one you start with
sglang serve --model-path "$MODEL" --host 127.0.0.1 --port 30000 --enable-metrics

# cache OFF — otherwise identical
sglang serve --model-path "$MODEL" --host 127.0.0.1 --port 30000 \
  --disable-radix-cache --enable-metrics
```

The official `vllm bench serve --dataset-name random` client sends random token prompts, so **prefix cache will not help on that sweep**. That is also how InferenceX runs: random tokens, no cache hits, so the on/off numbers should be close. To actually see radix cache win, you need a shared-prefix prompt set (same system prompt, different questions), which is the custom harness in section 7 of the study guide, not the random-dataset official bench.

When you do run a shared-prefix workload, watch `sglang:cache_hit_rate` and TTFT: a real hit should shrink prefill and therefore TTFT.

---

## 15. What to do next

1. Confirm the health curl and the one-shot chat request above.
2. Leave SGLang running, then run the client in [vllm-benchmark.md](./vllm-benchmark.md) with [bench/run_sglang_bench.sh](./bench/run_sglang_bench.sh).
3. Stop SGLang, start vLLM again (give it a `--max-model-len` of at least 16384 if you want the 8K mixes), and run [bench/run_vllm_bench.sh](./bench/run_vllm_bench.sh).
4. `python3 bench/summarize.py` on both result directories and paste the two tables into your week 7 write-up.

You do not need to deploy Dynamo or llm-d for this. Those sit above the engine. This doc is only the engine.
