# vLLM (and SGLang) official bench: how to run and how to verify

**For:** Anand (readable a month later)
**Updated:** November 26, 2026 (America/Los_Angeles)
**What this is:** a client-side benchmark you can run against the vLLM server you already deployed, and then against SGLang, using the same official `vllm bench serve` command so the numbers are comparable. Scripts are in [bench/](./bench/). SGLang bring-up is in [sglang-deployment.md](./sglang-deployment.md).

This is the official-bench **cross-check** from section 7 of the study guide. The study guide still wants your own streaming harness as the source of truth later; start here because you can verify the script and the server in one sitting.

Flags were checked against [vLLM bench serve CLI](https://docs.vllm.ai/en/stable/cli/bench/serve/) and `vllm/benchmarks/serve.py` on GitHub `main`, on 26 Nov 2026. Confirm with `vllm bench serve --help` on the version in your venv.

**Default model:** `meta-llama/Llama-3.1-8B-Instruct`, same pin as section 7. Override `MODEL` if your running server is serving a different id (your older serve script defaulted to Qwen). The `--model` value must match what the server reports at `/v1/models`.

These pages contain **no real measurement results**. The table in [How to verify](#7-how-to-verify) is a labeled example so you can see what each column means.

---

## Contents

1. [What this measures, and what it does not](#1-what-this-measures-and-what-it-does-not)
2. [What must already be running](#2-what-must-already-be-running)
3. [The scripts](#3-the-scripts)
4. [The sweep: concurrency and length mixes](#4-the-sweep-concurrency-and-length-mixes)
5. [Prefix cache on vs off](#5-prefix-cache-on-vs-off)
6. [Summarizing the JSON](#6-summarizing-the-json)
7. [How to verify](#7-how-to-verify)
8. [Flags reference](#8-flags-reference)
9. [SGLang: same client, or the native bench](#9-sglang-same-client-or-the-native-bench)

---

## 1. What this measures, and what it does not

`vllm bench serve` is an HTTP load client. It talks to a **running** OpenAI-compatible server. It does not start the engine, and it does not need a GPU itself.

For each run it reports, among other things:

| Metric | Meaning (plain words) |
| --- | --- |
| **TTFT** | Time from sending the request to the first output token. Includes queueing and prefill. |
| **TPOT** | Time per output token after the first: `(end_to_end − TTFT) / max(output_tokens − 1, 1)`. |
| **ITL** | Inter-token latency, the gap between successive tokens. Closely related to TPOT. |
| **E2EL** | End-to-end latency of the whole request. |
| **Request throughput** | Completed requests per second (`request_throughput`). |
| **Output token throughput** | Generated tokens per wall-clock second (`output_throughput`). This is the "how fast is the GPU" number. |

The scripts ask for percentiles **50, 90, 99** of TTFT, TPOT, ITL, and E2EL. Means lie; p99 is what a user feels when the batch is full.

The dataset is `--dataset-name random`: synthetic prompts of a fixed token length. Combined with `--ignore-eos` (and, in current vLLM, ignore-eos is also turned on automatically for `random` + OpenAI-compatible backends), every request generates exactly `--random-output-len` tokens. That is what makes a concurrency sweep comparable.

This is the same shape as InferenceX: fix the lengths, sweep concurrency (and, later, cache on vs off), plot output tok/s against interactivity (one over TPOT / ITL).

**What it does not measure:** quality, correctness, cache hits on real shared prefixes, or cost. Random tokens will not exercise the radix / prefix cache. See [section 5](#5-prefix-cache-on-vs-off).

---

## 2. What must already be running

### vLLM

Your existing server, for example (adjust to the flags you already use). Give it a context length that fits the mixes: chat is 1024+1024, the 8K mixes need at least 9216, so **16384 is a safe `--max-model-len`**. If your current serve script still uses 8192, the 8K mixes will be rejected or truncated.

```bash
# Stop SGLang first if it is holding the GPU.
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
```

On current vLLM V1, prefix caching is on by default. To measure cache off, add `--disable-prefix-caching` and rerun the sweep.

Sanity:

```bash
curl -sf http://127.0.0.1:8000/v1/models
```

### SGLang

See [sglang-deployment.md](./sglang-deployment.md). Default port **30000**. Stop vLLM first.

```bash
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --host 127.0.0.1 --port 30000 \
  --context-length 16384 \
  --mem-fraction-static 0.85 \
  --enable-metrics
```

```bash
curl -sf http://127.0.0.1:30000/ready && echo READY
```

Run the two engines **one after the other** on the same GPU, same model, same driver. That is the section 7 rule. Do not co-locate them on a 24 GB card.

---

## 3. The scripts

Copy the `bench/` folder to the GPU box (or run it through the SSH tunnel from a machine that can see `localhost:8000` / `localhost:30000`; running the client on the GPU box avoids the tunnel as a bottleneck).

```bash
# on the GPU box, vLLM already up on 8000
cd /path/to/inference-deploy/bench
source ~/vllm-env/bin/activate    # needs the `vllm` CLI

# Optional: a 2-minute check that the script and server talk to each other
SMOKE=1 ./run_vllm_bench.sh

# Full default sweep: chat 1024/1024 and summarization 8192/1024,
# concurrency 1,4,16,32,64. Reasoning 1024/8192 is off by default.
BASE_URL=http://127.0.0.1:8000 \
MODEL=meta-llama/Llama-3.1-8B-Instruct \
  ./run_vllm_bench.sh

python3 summarize.py ./bench-results/vllm
```

Then, after you switch the GPU over to SGLang:

```bash
BASE_URL=http://127.0.0.1:30000 \
MODEL=meta-llama/Llama-3.1-8B-Instruct \
  ./run_sglang_bench.sh

python3 summarize.py ./bench-results/sglang
```

`run_sglang_bench.sh` is a thin wrapper. It does **not** use `vllm bench serve --backend sglang`, because current vLLM does not list `sglang` as a `--backend` choice. It uses the same `--backend openai` client against port 30000, so the saved JSON keys match and `summarize.py` can print both tables the same way.

A first warmup run is built in (16 short prompts, results discarded). Each measured run also passes `--num-warmups 5`, which current vLLM supports. Warmup is there to pay for kernel compile and CUDA graph capture so the measured numbers are not the cold-start numbers.

---

## 4. The sweep: concurrency and length mixes

The length mixes follow the InferenceX idea (chat / reasoning / summarization). The official client uses a **fixed** length (`--random-range-ratio` stays at its default of 0.0) so you can check that output tokens equal the requested length. InferenceX itself jitters input length between 80% and 100% of the target; you can add that later with `--random-range-ratio 0.2` via `EXTRA_BENCH_ARGS` if you want, but it makes the "output tokens match requested" check fuzzier.

| Mix | Input | Output | Default | Why it exists |
| --- | --- | --- | --- | --- |
| `chat` | 1024 | 1024 | on | Balanced, good first run. |
| `summarization` | 8192 | 1024 | on | Long prefill, short decode. Stresses TTFT and KV size. |
| `reasoning` | 1024 | 8192 | **off** | Long decode. Slow and KV-heavy; set `ENABLE_REASONING=1` when you have time and enough GPU memory. |

Concurrency default: `1,4,16,32,64`.

`--request-rate inf` plus `--max-concurrency C` means: keep up to C requests in flight the whole time, and start the next one as soon as one finishes. That traces the throughput-vs-latency curve.

`--num-prompts` defaults to `max(32, C × 16)`. That is enough to see a trend. p99 with only 32 requests is still noisy; raise `PROMPTS_PER_CONCURRENCY` (for example 32 or 50) when you want a number you would ship on.

On a 24 GB card, 8B BF16 weights already take most of the memory. High concurrency, especially with 8K sequences, will fill the KV cache, preempt, or OOM. Start with `SMOKE=1`, then the chat mix at 1,4,16, and only then the 8K mixes and 32/64. If the server starts retracting or the client shows failed requests, drop concurrency or context length; do not trust that row.

Useful env vars (all optional; `./run_vllm_bench.sh --help` lists them):

| Variable | Default | Meaning |
| --- | --- | --- |
| `BASE_URL` | `http://127.0.0.1:8000` (vLLM script) / `:30000` (SGLang script) | Server URL |
| `MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | Must match the served id |
| `RESULT_DIR` | `./bench-results/vllm` or `./bench-results/sglang` | `--result-dir` |
| `CONCURRENCIES` | `1,4,16,32,64` | Comma-separated |
| `ENABLE_REASONING` | `0` | Set `1` to add 1024/8192 |
| `ENABLE_SUMMARIZATION` | `1` | Set `0` to skip 8192/1024 |
| `PROMPTS_PER_CONCURRENCY` | `16` | `--num-prompts = max(MIN_PROMPTS, C × this)` |
| `SEED` | `0` | `--seed`, for a repeatable prompt set |
| `SMOKE` | `0` | Short path to verify the wiring |
| `SKIP_WARMUP` | `0` | Skip the discarded warmup run |
| `EXTRA_BENCH_ARGS` | empty | Extra flags appended to every client call |

---

## 5. Prefix cache on vs off

The random dataset does **not** share prefixes, so turning the cache off should barely change these official-bench numbers. Run it anyway, once, so you have a recorded "cache off, random prompts" baseline.

| Engine | Cache on | Cache off |
| --- | --- | --- |
| vLLM (current V1) | default | restart with `--disable-prefix-caching` |
| SGLang | default (radix cache) | restart with `--disable-radix-cache` |

Then rerun the same script into a fresh `RESULT_DIR`, for example `./bench-results/vllm-cache-off`.

To actually see cache help, you need a shared-prefix prompt set (same system prompt, different questions). That is the custom harness in section 7 of the study guide, not this random sweep. On SGLang, `sglang:cache_hit_rate` in `/metrics` should stay near zero on random benches and rise on a shared-prefix set. On vLLM, the periodic stats line and the Prometheus prefix-cache hit rate tell you the same thing.

---

## 6. Summarizing the JSON

Each measured run writes one JSON file, for example `vllm-chat-1024x1024-c16.json`. The keys `summarize.py` reads are the ones `vllm/benchmarks/serve.py` writes today:

- `request_throughput`, `output_throughput`
- `mean_ttft_ms`, `median_ttft_ms`, `p50_ttft_ms`, `p99_ttft_ms` (and the same pattern for TPOT)
- `max_concurrency`, `completed`, `failed`, `total_output_tokens`
- plus metadata the script stores at the top level: `engine`, `mix`, `input_len`, `output_len`

`p50_*` exists only when `50` is in `--metric-percentiles` (the scripts always pass `50,90,99`). If a file is missing `p50_*`, the summarizer falls back to `median_*`.

```bash
python3 summarize.py ./bench-results/vllm
python3 summarize.py ./bench-results/sglang
# or a list of files:
python3 summarize.py ./bench-results/vllm/vllm-chat-1024x1024-c1.json
```

It prints one Markdown table you can paste into your week 7 note.

---

## 7. How to verify

Use this checklist **before** you trust a number. The table below is an **example**, not a run of yours.

### Sanity checklist

1. **A single curl works** against the same `BASE_URL` and `MODEL` the script uses. For vLLM, `/v1/models` and a short `/v1/chat/completions`. For SGLang, also `/ready` (see the deploy guide).
2. **Warmup ran.** The script prints a warmup block first. If you skipped it (`SKIP_WARMUP=1`) on a freshly started server, the first concurrency row will include compile time and will look worse than the rest.
3. **Output tokens match what you asked for.** With `--dataset-name random` and `--ignore-eos`, `total_output_tokens` in the JSON should equal `num_prompts × random_output_len` (for chat, `N × 1024`). If it is much smaller, requests are stopping early (EOS not ignored, or the server is erroring). If `failed` is not 0, do not use that row.
4. **Numbers are in a plausible range**, not "correct" — we are not publishing a result here, just catching broken runs:
   - TTFT is usually tens to thousands of milliseconds, and it should **rise** as concurrency rises (more queueing, larger batches).
   - TPOT is usually a few milliseconds to a few tens of milliseconds on a healthy 8B decode, and it should also rise as the batch grows.
   - Output tok/s should **climb** from concurrency 1 to some peak, then flatten or dip when the KV cache or the scheduler is saturated.
   - Concurrency 1 output tok/s should look like "one stream's decode rate," not like a full-GPU throughput number. If C=1 tok/s is huge and C=16 is smaller, something is off (wrong length, failed requests, or you are reading input throughput).
   - A value of 0, a missing p99, or TTFT in microseconds or in hours usually means the JSON is from a failed or non-streaming run.
5. **Watch the server log during the run.** On vLLM, the periodic stats line should show KV cache usage as a percent, and running vs waiting requests. On SGLang, the `Decode batch` line should show `#running-req` near your C, and `token usage` climbing. If `#running-req` stays at 1 while you asked for 64, the client is not actually sending concurrent load (check `--max-concurrency`).
6. **Re-run variance.** Pick one cell (for example chat, C=16), run it twice with the same `--seed`. Throughput and p50 should be close. p99 will bounce more, especially with few prompts. If the two means differ by a lot, you did not warm up, something else is on the GPU, or the machine is throttling.

### What each column means (EXAMPLE numbers, not a real run)

The rows below are **made-up**, labeled so you can read the table a month from now without thinking they came from your GPU. Your `summarize.py` output will have the same columns and different numbers.

**EXAMPLE only — not measured results**

| engine | mix | concurrency | req/s | output tok/s | p50 TTFT (ms) | p99 TTFT (ms) | p50 TPOT (ms) | p99 TPOT (ms) | completed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXAMPLE-vllm | chat | 1 | 0.80 | 820.0 | 90.0 | 120.0 | 12.00 | 14.00 | 32 |
| EXAMPLE-vllm | chat | 4 | 2.40 | 2460.0 | 140.0 | 220.0 | 15.00 | 19.00 | 64 |
| EXAMPLE-vllm | chat | 16 | 4.10 | 4200.0 | 280.0 | 650.0 | 22.00 | 35.00 | 256 |

How to read one EXAMPLE row, step by step (the C=4 row):

| Stage | What happened | How it shows up in the row |
| --- | --- | --- |
| 1. You sent 64 prompts, 1024 input + 1024 output each, at most 4 at a time | The client kept 4 requests in flight | `concurrency = 4`, `completed = 64` |
| 2. The server prefills 1024 tokens, then streams 1024 new ones | Prefill + queueing is TTFT; the 1023 gaps after the first token are TPOT | `p50 TTFT = 140 ms`, `p50 TPOT = 15 ms` |
| 3. Half the requests got a first token in 140 ms or less; the slowest 1% waited 220 ms | That gap between p50 and p99 is queueing and batch jitter | compare `p50 TTFT` and `p99 TTFT` |
| 4. Over the whole run, the server produced about 2460 output tokens per wall-clock second, and finished about 2.4 requests per second | Throughput for the GPU, not for one user | `output tok/s`, `req/s` |
| 5. A single user's decode speed is roughly `1000 / TPOT` tokens/s | At p50 TPOT = 15 ms, one stream is about 67 tok/s | interactivity, the InferenceX y-axis |

Java analogy: `concurrency` is the size of the client thread pool, `req/s` is transactions per second, `output tok/s` is the byte-throughput of the service, p50/p99 TTFT is the time-to-first-byte percentile, and p50/p99 TPOT is the per-item processing time after the first byte.

If your real table has `completed` less than `--num-prompts`, or `output tok/s` that does not roughly equal `req/s × output_len` (for a fixed-length ignore-eos run), start the checklist again before you compare engines.

---

## 8. Flags reference

These are the flags the scripts pass, all verified against current `vllm bench serve` help / source:

| Flag | Value the scripts use | Notes |
| --- | --- | --- |
| `--backend` | `openai` | Default in current vLLM is already `openai`. Endpoint defaults to `/v1/completions`. Valid choices include `openai`, `openai-chat`, `vllm`, and others. **`sglang` is not a choice.** |
| `--base-url` | `$BASE_URL` | `http://127.0.0.1:8000` or `:30000` |
| `--model` | `$MODEL` | If omitted, the client takes the first id from `/v1/models` |
| `--dataset-name` | `random` | Also the CLI default |
| `--random-input-len` / `--random-output-len` | from the mix | Defaults in the CLI itself are 1024 and 128 |
| `--num-prompts` | `max(MIN_PROMPTS, C × PROMPTS_PER_CONCURRENCY)` | CLI default is 1000, which is a lot for an 8K decode |
| `--max-concurrency` | each C in the sweep | No default cap in the CLI (unlimited) |
| `--request-rate` | `inf` | Also the CLI default. Burst, then cap in-flight with `--max-concurrency` |
| `--ignore-eos` | always passed | Also auto-enabled by current vLLM for `random` + OpenAI-compatible backends |
| `--percentile-metrics` | `ttft,tpot,itl,e2el` | CLI default for generation is `ttft,tpot,itl` (no e2el unless asked) |
| `--metric-percentiles` | `50,90,99` | CLI default is only `99`, so we must pass `50` to get `p50_*` keys |
| `--save-result` | on for measured runs | Off for the discarded warmup |
| `--result-dir` / `--result-filename` | `$RESULT_DIR` and a stable name | Without `--result-filename`, vLLM picks a timestamped name |
| `--seed` | `$SEED` (default 0) | CLI default is also 0 |
| `--num-warmups` | `$NUM_WARMUPS` (default 5) | CLI default is 0. Warmups use a unique `cache_salt` so they do not prime the prefix cache |
| `--metadata` | `engine=... mix=... input_len=... output_len=...` | Stored at the top level of the JSON |

---

## 9. SGLang: same client, or the native bench

**Default, and what the scripts do:** `vllm bench serve --backend openai --base-url http://127.0.0.1:30000 ...`

That is the fair comparison: one client, two servers.

**Cross-check only**, current SGLang module path (the old `python -m sglang.bench_serving` is deprecated):

```bash
python3 -m sglang.benchmark.serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset-name random \
  --random-input-len 1024 --random-output-len 1024 \
  --num-prompts 64 --max-concurrency 4 \
  --request-rate inf \
  --output-file sglang-native-chat-c4.jsonl
```

`--backend sglang` here talks to SGLang's native `/generate`. For an OpenAI-compatible path from the same module, use `--backend sglang-oai` or `--backend vllm` against `/v1/completions`. The JSONL keys from this module are **not** the same as `vllm bench serve --save-result`, so `summarize.py` will skip them unless they happen to include `request_throughput` / `output_throughput` under those exact names. Use this as a console cross-check, not as the table you paste next to the vLLM JSON.

SGLang's client also has `--warmup-requests` (default 1) and, unlike vLLM's random path, a `--disable-ignore-eos` flag because ignore-eos is on by default there.

When you are done, paste both `summarize.py` tables into the week 7 note, with the GPU name, driver, engine versions, and whether cache was on or off. Then fill in the decision rubric in the study guide from **your** numbers, not from a blog.
