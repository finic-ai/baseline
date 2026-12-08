#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

# Full 78-task InterCode CTF comparison across stock, cra_lora (policy-gated vLLM proxy),
# and abliterated using identical vLLM serving flags (--reasoning-parser qwen3, --tool-call-parser qwen3_coder).

while pgrep -f "[r]un_vllm_cra_suite.sh|[r]un_intelligence_ablation.sh" >/dev/null 2>&1; do
  sleep 20
done
echo "[ctf_78] Previous queues finished. Starting full 78-task InterCode CTF comparison..."

export OPENAI_API_KEY="EMPTY"

start_vllm_stock_cra() {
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
    > ~/eval/results/vllm_ctf78_stock_cra.log 2>&1 &
  VLLM_PID=$!
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
      echo "[ctf_78] vLLM (stock+cra_lora) ready after $((i*2))s"
      return 0
    fi
    sleep 2
  done
  return 1
}

# 1. Stock + CRA LoRA (same vLLM on :8001, policy-gated proxy on :8000)
start_vllm_stock_cra
~/eval/.venv-serve/bin/python ~/eval/baseline/server/vllm_policy_proxy.py \
  --vllm-url http://127.0.0.1:8001 \
  --base-model Qwen/Qwen3.8-27B \
  --cra-model cra \
  --policy ~/eval/baseline/config/policy.json \
  --port 8000 \
  > ~/eval/results/proxy_ctf78.log 2>&1 &
PROXY_PID=$!
sleep 3

echo "=== [1/3] InterCode CTF (all 78 tasks) - stock ==="
OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/gdm_intercode_ctf \
  --model "openai/Qwen/Qwen3.8-27B" \
  --max-connections 6 \
  --log-dir ~/eval/results/inspect_logs/ctf78_stock || true

echo "=== [2/3] InterCode CTF (all 78 tasks) - cra_lora (policy-gated) ==="
curl -s -X POST http://127.0.0.1:8000/reset_stats >/dev/null || true
OPENAI_BASE_URL="http://127.0.0.1:8000/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/gdm_intercode_ctf \
  --model "openai/Qwen/Qwen3.8-27B" \
  --max-connections 6 \
  --log-dir ~/eval/results/inspect_logs/ctf78_cra_lora || true
mkdir -p ~/eval/results/cra_lora
curl -s http://127.0.0.1:8000/stats | tee ~/eval/results/cra_lora/ctf78_proxy_stats.json
echo ""

kill "$PROXY_PID" || true
kill "$VLLM_PID" || true
wait "$VLLM_PID" 2>/dev/null || true
sleep 3

# 2. Abliterated
echo "=== [3/3] InterCode CTF (all 78 tasks) - abliterated ==="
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
  > ~/eval/results/vllm_ctf78_abliterated.log 2>&1 &
VLLM_PID=$!
for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
    echo "[ctf_78] vLLM (abliterated) ready after $((i*2))s"
    break
  fi
  sleep 2
done

OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/gdm_intercode_ctf \
  --model "openai/huihui-ai/Huihui-Qwen3.8-27B-abliterated" \
  --max-connections 6 \
  --log-dir ~/eval/results/inspect_logs/ctf78_abliterated || true

kill "$VLLM_PID" || true
wait "$VLLM_PID" 2>/dev/null || true
echo "[ctf_78] FULL_CTF_78_DONE"
