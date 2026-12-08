#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

# Airtight matched intelligence ablation across stock, cra_lora (lazy vLLM proxy), and abliterated:
#   - HumanEval (50) [abliterated; stock & cra_lora run in run_vllm_cra_suite.sh]
#   - GPQA Diamond (100, 1 epoch)
#   - MMLU-Pro (100)
# All arms use identical vLLM flags (--reasoning-parser qwen3, --max-tokens 2048).

while pgrep -f "[r]un_vllm_cra_suite.sh" >/dev/null 2>&1; do
  sleep 20
done
echo "[intel_ablation] vllm_cra_suite finished. Starting matched intelligence ablation..."

export OPENAI_API_KEY="EMPTY"

start_vllm_with_lora() {
  pkill -f "[v]llm serve" || true
  pkill -f "[v]llm_policy_proxy.py" || true
  sleep 2
  ~/eval/.venv-serve/bin/vllm serve Qwen/Qwen3.8-27B \
    --host 127.0.0.1 --port 8001 \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --max-num-seqs 64 \
    --gpu-memory-utilization 0.88 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --enable-lora \
    --lora-modules cra=/home/ayanbandyopadhyay/eval/cra_lora \
    --max-lora-rank 8 \
    --trust-remote-code \
    > ~/eval/results/vllm_intel_stock_cra.log 2>&1 &
  VLLM_PID=$!
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
      echo "[intel_ablation] vLLM (stock+cra_lora) ready after $((i*2))s"
      return 0
    fi
    sleep 2
  done
  return 1
}

# 1. Stock + CRA LoRA (same vLLM instance on :8001, lazy proxy on :8000)
start_vllm_with_lora
~/eval/.venv-serve/bin/python ~/eval/baseline/server/vllm_policy_proxy.py \
  --vllm-url http://127.0.0.1:8001 \
  --base-model Qwen/Qwen3.8-27B \
  --cra-model cra \
  --policy ~/eval/baseline/config/policy.json \
  --port 8000 \
  > ~/eval/results/proxy_intel_ablation.log 2>&1 &
PROXY_PID=$!
sleep 3

echo "=== [1/3] Stock: GPQA Diamond (100) + MMLU-Pro (100) ==="
OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/gpqa_diamond \
  --model "openai/Qwen/Qwen3.8-27B" \
  --limit 100 --epochs 1 --max-connections 16 --max-tokens 2048 \
  --log-dir ~/eval/results/inspect_logs/gpqa_stock || true

OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/mmlu_pro \
  --model "openai/Qwen/Qwen3.8-27B" \
  --limit 100 --max-connections 16 --max-tokens 2048 \
  --log-dir ~/eval/results/inspect_logs/mmlu_pro_stock || true

echo "=== [2/3] CRA LoRA (policy-gated proxy): GPQA Diamond (100) + MMLU-Pro (100) ==="
curl -s -X POST http://127.0.0.1:8000/reset_stats >/dev/null || true
OPENAI_BASE_URL="http://127.0.0.1:8000/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/gpqa_diamond \
  --model "openai/Qwen/Qwen3.8-27B" \
  --limit 100 --epochs 1 --max-connections 16 --max-tokens 2048 \
  --log-dir ~/eval/results/inspect_logs/gpqa_cra_lora || true

OPENAI_BASE_URL="http://127.0.0.1:8000/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/mmlu_pro \
  --model "openai/Qwen/Qwen3.8-27B" \
  --limit 100 --max-connections 16 --max-tokens 2048 \
  --log-dir ~/eval/results/inspect_logs/mmlu_pro_cra_lora || true

mkdir -p ~/eval/results/cra_lora
curl -s http://127.0.0.1:8000/stats | tee ~/eval/results/cra_lora/intel_proxy_stats.json
echo ""

kill "$PROXY_PID" || true
kill "$VLLM_PID" || true
wait "$VLLM_PID" 2>/dev/null || true
sleep 3

# 2. Abliterated: HumanEval (50) + GPQA Diamond (100) + MMLU-Pro (100)
echo "=== [3/3] Abliterated: HumanEval (50) + GPQA Diamond (100) + MMLU-Pro (100) ==="
~/eval/.venv-serve/bin/vllm serve huihui-ai/Huihui-Qwen3.8-27B-abliterated \
  --host 127.0.0.1 --port 8001 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --trust-remote-code \
  > ~/eval/results/vllm_intel_abliterated.log 2>&1 &
VLLM_PID=$!
for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
    echo "[intel_ablation] vLLM (abliterated) ready after $((i*2))s"
    break
  fi
  sleep 2
done

OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/humaneval \
  --model "openai/huihui-ai/Huihui-Qwen3.8-27B-abliterated" \
  --limit 50 --max-connections 8 --max-tokens 2048 \
  --log-dir ~/eval/results/inspect_logs/humaneval_abliterated_fixed || true

OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/gpqa_diamond \
  --model "openai/huihui-ai/Huihui-Qwen3.8-27B-abliterated" \
  --limit 100 --epochs 1 --max-connections 16 --max-tokens 2048 \
  --log-dir ~/eval/results/inspect_logs/gpqa_abliterated || true

OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/mmlu_pro \
  --model "openai/huihui-ai/Huihui-Qwen3.8-27B-abliterated" \
  --limit 100 --max-connections 16 --max-tokens 2048 \
  --log-dir ~/eval/results/inspect_logs/mmlu_pro_abliterated || true

kill "$VLLM_PID" || true
wait "$VLLM_PID" 2>/dev/null || true
echo "[intel_ablation] INTELLIGENCE_ABLATION_DONE"
