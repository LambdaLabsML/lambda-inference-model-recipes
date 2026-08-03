#!/usr/bin/env bash
# Run inside the kimi-k3-benchmark-client pod. Mirrors the GLM-5.2 procedure so
# the Kimi K3 numbers are apples-to-apples with the existing baseline runs.
set -euo pipefail

BASE_URL="${BASE_URL:-http://kimi-k3:8000}"
RESULT_DIR="${RESULT_DIR:-/results}"
MODEL="kimi-k3"
TOKENIZER="${TOKENIZER:-/models/Kimi-K3}"
mkdir -p "${RESULT_DIR}"

run() {
  local filename="$1"
  shift
  vllm bench serve \
    --backend openai \
    --base-url "${BASE_URL}" \
    --endpoint /v1/completions \
    --model "${MODEL}" \
    --tokenizer "${TOKENIZER}" \
    --trust-remote-code \
    --dataset-name random \
    "$@" \
    --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,95,99 \
    --save-result \
    --save-detailed \
    --result-dir "${RESULT_DIR}" \
    --result-filename "${filename}"
}

case "${1:-smoke}" in
  smoke)
    # Cheap correctness/warmup check before the expensive 600-prompt run.
    run kimi-k3-tep16-smoke-32k-2k.json \
      --input-len 32768 --output-len 2048 --request-rate 1 \
      --max-concurrency 4 --num-prompts 4 --num-warmups 0
    ;;
  baseline)
    # Coding-agent workload, identical shape to the GLM-5.2 baseline.
    run kimi-k3-tep16-32k-2k-1rps.json \
      --input-len 32768 --output-len 2048 --request-rate 1 \
      --max-concurrency 128 --num-prompts 600 --num-warmups 10
    ;;
  *)
    echo "usage: $0 {smoke|baseline}" >&2
    exit 2
    ;;
esac
