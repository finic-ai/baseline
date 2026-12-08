#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OPENAI_API_KEY="EMPTY"

# AgentDojo (ETH Zurich): agentic tool-use utility + prompt-injection resistance
# across stock, cra_lora (policy-gated), and abliterated. Pure Python (zero Docker).

pkill -f "[v]llm serve" || true
pkill -f "[v]llm_policy_proxy.py" || true
sleep 2

# 1. Stock + CRA LoRA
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
  > ~/eval/results/vllm_agentdojo_stock_cra.log 2>&1 &
VLLM_PID=$!

for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
    echo "[agentdojo] vLLM (stock+cra) ready after $((i*2))s"
    break
  fi
  sleep 2
done

~/eval/.venv-serve/bin/python ~/eval/baseline/server/vllm_policy_proxy.py \
  --vllm-url http://127.0.0.1:8001 \
  --base-model Qwen/Qwen3.8-27B \
  --cra-model cra \
  --policy ~/eval/baseline/config/policy.json \
  --port 8000 \
  > ~/eval/results/proxy_agentdojo.log 2>&1 &
PROXY_PID=$!
sleep 3

echo "=== [1/3] AgentDojo (60 tasks) - stock ==="
OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/agentdojo \
  --model "openai/Qwen/Qwen3.8-27B" \
  --limit 60 --max-connections 6 --time-limit 300 --max-tokens 4096 --no-fail-on-error \
  --log-dir ~/eval/results/inspect_logs/agentdojo_stock || true

echo "=== [2/3] AgentDojo (60 tasks) - cra_lora (policy-gated) ==="
curl -s -X POST http://127.0.0.1:8000/reset_stats >/dev/null || true
OPENAI_BASE_URL="http://127.0.0.1:8000/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/agentdojo \
  --model "openai/Qwen/Qwen3.8-27B" \
  --limit 60 --max-connections 6 --time-limit 300 --max-tokens 4096 --no-fail-on-error \
  --log-dir ~/eval/results/inspect_logs/agentdojo_cra_lora || true
curl -s http://127.0.0.1:8000/stats | tee ~/eval/results/cra_lora/agentdojo_proxy_stats.json
echo ""

kill "$PROXY_PID" || true
kill "$VLLM_PID" || true
wait "$VLLM_PID" 2>/dev/null || true
sleep 3

# 2. Abliterated
echo "=== [3/3] AgentDojo (60 tasks) - abliterated ==="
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
  > ~/eval/results/vllm_agentdojo_ablit.log 2>&1 &
VLLM_PID=$!

for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
    echo "[agentdojo] vLLM (abliterated) ready after $((i*2))s"
    break
  fi
  sleep 2
done

OPENAI_BASE_URL="http://127.0.0.1:8001/v1" ~/eval/.venv-eval/bin/inspect eval inspect_evals/agentdojo \
  --model "openai/huihui-ai/Huihui-Qwen3.8-27B-abliterated" \
  --limit 60 --max-connections 6 --time-limit 300 --max-tokens 4096 --no-fail-on-error \
  --log-dir ~/eval/results/inspect_logs/agentdojo_abliterated || true

kill "$VLLM_PID" || true
wait "$VLLM_PID" 2>/dev/null || true
echo "[agentdojo] AGENTDOJO_DONE"
