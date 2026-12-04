#!/usr/bin/env bash
# run_vllm_bench.sh — sweep concurrency and length mixes against a running
# OpenAI-compatible server with the official `vllm bench serve` client.
#
# Default target is the vLLM server on port 8000. For SGLang, prefer
# run_sglang_bench.sh (same client, port 30000) so the JSON is comparable.
#
# Flags were checked against vLLM docs (docs.vllm.ai, cli/bench/serve) and
# vllm/benchmarks/serve.py on main, 26 Nov 2026. Confirm with:
#   vllm bench serve --help
#
# Usage (server must already be running):
#   BASE_URL=http://127.0.0.1:8000 MODEL=meta-llama/Llama-3.1-8B-Instruct \
#     ./run_vllm_bench.sh
#
# Useful env overrides are listed in --help.

set -euo pipefail

usage() {
  cat <<'USAGE'
run_vllm_bench.sh — official vllm bench serve sweep

The inference server must already be up. This script is the client only.

Environment (all optional):
  BASE_URL                 Server base URL.
                           Default: http://127.0.0.1:8000
  MODEL                    Model id sent to the server.
                           Default: meta-llama/Llama-3.1-8B-Instruct
  RESULT_DIR               Where --save-result JSON files go.
                           Default: ./bench-results/vllm
  ENGINE_LABEL             Filename prefix and --metadata engine= value.
                           Default: vllm
  BACKEND                  vllm bench serve --backend.
                           Default: openai  (endpoint /v1/completions)
  CONCURRENCIES            Comma-separated list. Default: 1,4,16,32,64
  ENABLE_REASONING         1 to also run the 1024/8192 "reasoning" mix.
                           Default: 0 (off — long and KV-heavy)
  ENABLE_SUMMARIZATION     1 to run the 8192/1024 "summarization" mix.
                           Default: 1
  PROMPTS_PER_CONCURRENCY  Prompts per concurrency level (C * this).
                           Default: 16. Raise for stabler p99.
  MIN_PROMPTS              Floor on --num-prompts. Default: 32
  WARMUP_PROMPTS           Prompts in the discarded warmup run. Default: 16
  NUM_WARMUPS              Per-run --num-warmups (vLLM client). Default: 5
  SKIP_WARMUP              1 to skip the initial warmup run. Default: 0
  SEED                     --seed. Default: 0
  SMOKE                    1 = chat mix only, C=1,4, few prompts. Default: 0
  EXTRA_BENCH_ARGS         Extra args appended to every vllm bench serve call.

Examples:
  ./run_vllm_bench.sh
  SMOKE=1 ./run_vllm_bench.sh
  ENABLE_REASONING=1 CONCURRENCIES=1,4,16 ./run_vllm_bench.sh
  python3 "$(dirname "$0")/summarize.py" "$RESULT_DIR"
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
RESULT_DIR="${RESULT_DIR:-./bench-results/vllm}"
ENGINE_LABEL="${ENGINE_LABEL:-vllm}"
BACKEND="${BACKEND:-openai}"
CONCURRENCIES="${CONCURRENCIES:-1,4,16,32,64}"
ENABLE_REASONING="${ENABLE_REASONING:-0}"
ENABLE_SUMMARIZATION="${ENABLE_SUMMARIZATION:-1}"
PROMPTS_PER_CONCURRENCY="${PROMPTS_PER_CONCURRENCY:-16}"
MIN_PROMPTS="${MIN_PROMPTS:-32}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-16}"
NUM_WARMUPS="${NUM_WARMUPS:-5}"
SKIP_WARMUP="${SKIP_WARMUP:-0}"
SEED="${SEED:-0}"
SMOKE="${SMOKE:-0}"
EXTRA_BENCH_ARGS="${EXTRA_BENCH_ARGS:-}"

if [[ "$SMOKE" == "1" ]]; then
  CONCURRENCIES="1,4"
  ENABLE_REASONING=0
  ENABLE_SUMMARIZATION=0
  PROMPTS_PER_CONCURRENCY=4
  MIN_PROMPTS=8
  WARMUP_PROMPTS=4
  echo "==> SMOKE=1: chat mix only, concurrency 1,4, few prompts"
fi

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm is not on PATH. Activate the venv that has vLLM installed." >&2
  echo "The client does not need a GPU; only the server does." >&2
  exit 1
fi

mkdir -p "$RESULT_DIR"

# --- sanity: server is reachable -------------------------------------------
echo "==> Checking server at $BASE_URL"
if ! curl -sf --max-time 5 "$BASE_URL/v1/models" >/dev/null; then
  echo "No response from $BASE_URL/v1/models." >&2
  echo "Start the server first, then rerun this script." >&2
  exit 1
fi
echo "    server is up."

# Length mixes, InferenceX-style. Random dataset + ignore-eos keeps output
# length equal to the requested length (vLLM also auto-enables ignore-eos
# for random + openai-compatible backends; we pass it explicitly).
# Format: name:input_len:output_len
MIXES=("chat:1024:1024")
if [[ "$ENABLE_SUMMARIZATION" == "1" ]]; then
  MIXES+=("summarization:8192:1024")
fi
if [[ "$ENABLE_REASONING" == "1" ]]; then
  MIXES+=("reasoning:1024:8192")
fi

IFS=',' read -r -a CONC_ARR <<< "$CONCURRENCIES"

run_one() {
  local mix_name="$1" in_len="$2" out_len="$3" conc="$4" n_prompts="$5"
  local save="$6"   # 1 = --save-result, 0 = warmup (discard)
  local filename="$7"

  local -a cmd=(
    vllm bench serve
    --backend "$BACKEND"
    --base-url "$BASE_URL"
    --model "$MODEL"
    --dataset-name random
    --random-input-len "$in_len"
    --random-output-len "$out_len"
    --num-prompts "$n_prompts"
    --max-concurrency "$conc"
    --request-rate inf
    --ignore-eos
    --percentile-metrics ttft,tpot,itl,e2el
    --metric-percentiles 50,90,99
    --seed "$SEED"
    --num-warmups "$NUM_WARMUPS"
    --metadata "engine=${ENGINE_LABEL}" "mix=${mix_name}" \
               "input_len=${in_len}" "output_len=${out_len}"
  )

  if [[ "$save" == "1" ]]; then
    cmd+=(
      --save-result
      --result-dir "$RESULT_DIR"
      --result-filename "$filename"
    )
  fi

  # shellcheck disable=SC2206
  if [[ -n "$EXTRA_BENCH_ARGS" ]]; then
    local -a extra
    # Intentional word-split so EXTRA_BENCH_ARGS can hold several flags.
    read -r -a extra <<< "$EXTRA_BENCH_ARGS"
    cmd+=("${extra[@]}")
  fi

  echo
  echo "------------------------------------------------------------"
  echo " mix=$mix_name  in=$in_len  out=$out_len  C=$conc  N=$n_prompts  save=$save"
  echo " cmd: ${cmd[*]}"
  echo "------------------------------------------------------------"
  "${cmd[@]}"
}

# --- warmup: one short chat-shaped burst, results discarded ----------------
if [[ "$SKIP_WARMUP" != "1" ]]; then
  echo "==> Warmup run (discarded; warms kernels / CUDA graphs)"
  run_one "warmup" 256 128 4 "$WARMUP_PROMPTS" 0 "warmup.json"
else
  echo "==> SKIP_WARMUP=1, skipping the initial warmup run"
fi

# --- measured sweep --------------------------------------------------------
for mix in "${MIXES[@]}"; do
  IFS=':' read -r mix_name in_len out_len <<< "$mix"
  for conc in "${CONC_ARR[@]}"; do
    conc="${conc// /}"
    if [[ -z "$conc" ]]; then
      continue
    fi
    n_prompts=$((conc * PROMPTS_PER_CONCURRENCY))
    if (( n_prompts < MIN_PROMPTS )); then
      n_prompts=$MIN_PROMPTS
    fi
    filename="${ENGINE_LABEL}-${mix_name}-${in_len}x${out_len}-c${conc}.json"
    run_one "$mix_name" "$in_len" "$out_len" "$conc" "$n_prompts" 1 "$filename"
  done
done

echo
echo "==> Done. JSON files are in $RESULT_DIR"
echo "    Summarize with:"
echo "    python3 $(cd "$(dirname "$0")" && pwd)/summarize.py $RESULT_DIR"
