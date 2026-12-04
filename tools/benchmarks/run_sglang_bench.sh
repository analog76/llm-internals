#!/usr/bin/env bash
# run_sglang_bench.sh — same sweep as run_vllm_bench.sh, pointed at SGLang.
#
# Why this wraps `vllm bench serve --backend openai` rather than
# `vllm bench serve --backend sglang`: current vLLM (docs.vllm.ai
# cli/bench/serve, Nov 2026) does not list `sglang` as a --backend choice.
# Both engines speak OpenAI /v1/completions, so the same client against
# port 30000 keeps the JSON keys identical for summarize.py.
#
# Native SGLang client (cross-check only; different JSON/JSONL keys):
#   python3 -m sglang.benchmark.serving --backend sglang \
#     --host 127.0.0.1 --port 30000 \
#     --model meta-llama/Llama-3.1-8B-Instruct \
#     --dataset-name random --random-input-len 1024 --random-output-len 1024 \
#     --num-prompts 32 --max-concurrency 4 --request-rate inf
#   (python -m sglang.bench_serving is deprecated; use sglang.benchmark.serving)
#
# Usage (SGLang must already be running on port 30000):
#   BASE_URL=http://127.0.0.1:30000 MODEL=meta-llama/Llama-3.1-8B-Instruct \
#     ./run_sglang_bench.sh

set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'USAGE'
run_sglang_bench.sh — same sweep as run_vllm_bench.sh, against SGLang.

The SGLang server must already be up (default http://127.0.0.1:30000).

This is a thin wrapper around run_vllm_bench.sh. It only changes the
default BASE_URL, RESULT_DIR and ENGINE_LABEL. All other env vars
(MODEL, CONCURRENCIES, ENABLE_REASONING, SMOKE, …) work the same way.
See run_vllm_bench.sh --help.
USAGE
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export BASE_URL="${BASE_URL:-http://127.0.0.1:30000}"
export RESULT_DIR="${RESULT_DIR:-./bench-results/sglang}"
export ENGINE_LABEL="${ENGINE_LABEL:-sglang}"
# Keep the same OpenAI-compatible backend as the vLLM sweep so results
# are comparable. Override with BACKEND=... only if you know you need it.
export BACKEND="${BACKEND:-openai}"

exec "$SCRIPT_DIR/run_vllm_bench.sh" "$@"
