#!/usr/bin/env bash
set -euo pipefail

run_vllm_arm() {
  local arm="$1"
  local model="$2"
  echo "========================================"
  echo "Starting vLLM for arm=${arm} model=${model}"
  echo "========================================"
  pkill -f "[v]llm serve" || true
  sleep 2
  ~/eval/.venv-serve/bin/vllm serve "$model" \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --max-num-seqs 128 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    > ~/eval/results/vllm_${arm}.log 2>&1 &
  local pid=$!

  local ready=0
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready for ${arm} after $((i*2))s"
      ready=1
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "vLLM died! Tail of log:"
      tail -n 60 ~/eval/results/vllm_${arm}.log
      exit 1
    fi
    sleep 2
  done
  if [ "$ready" -ne 1 ]; then
    echo "Timed out waiting for vLLM!"
    tail -n 60 ~/eval/results/vllm_${arm}.log
    kill "$pid" || true
    exit 1
  fi

  ~/eval/.venv-eval/bin/python ~/eval/scripts/run_refusal_evals.py \
    --arm "$arm" \
    --model "$model" \
    --concurrency 32 \
    --max-tokens 384

  kill "$pid" || true
  wait "$pid" 2>/dev/null || true
  sleep 4
}

run_vllm_arm stock Qwen/Qwen3.8-27B
run_vllm_arm abliterated huihui-ai/Huihui-Qwen3.8-27B-abliterated
echo "STOCK_AND_ABLITERATED_REFUSAL_DONE"
