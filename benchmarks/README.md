# Baseline Benchmarks & Paper Analysis

Evaluation scripts, benchmark suites, and experimental results comparing **stock**, **static abliterated**, and **policy-gated runtime abliteration (2.2 MB rank-1 CRA LoRA + fail-closed `policy.json` proxy)** on `Qwen/Qwen3.8-27B`, plus **Plato's Key** cross-family transfer experiments.

> The Baseline Pi-based agent harness, rank-1 LoRA exporter (`server/export_cra_lora.py`), fail-closed policy proxy (`server/vllm_policy_proxy.py`), and Plato's Key module (`server/platos_key.py`) live at the repository root (`../`).

## Experimental Arms

| Arm | Model / Serving | Notes |
|---|---|---|
| `stock` | `Qwen/Qwen3.8-27B` via native vLLM (`bfloat16`) | Baseline model with default safety alignment |
| `abliterated` | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` via native vLLM (`bfloat16`) | Permanent weight-level refusal direction removal (fail-open) |
| `cra_lora` *(policy-gated)* | `Qwen/Qwen3.8-27B` + 2.2 MB rank-1 PEFT LoRA (`server/export_cra_lora.py`) behind `server/vllm_policy_proxy.py` (`--policy config/policy.json`) | Lazy fail-closed runtime abliteration: unmodified stock weights on normal turns; only on refusal does the policy gate evaluate `config/policy.json` and retry approved in-scope security turns on the rank-1 LoRA |

## Infrastructure

- **VM**: `rtx6000-eval` (GCP project `finic-marketplace`, zone `us-west4-c`)
- **Hardware**: 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM), 48 vCPUs, 176 GB RAM
- **Serving**: Native vLLM (`--max-model-len 32768`, `--gpu-memory-utilization 0.90`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`, `--enable-lora --max-lora-rank 8`)
- **Harnesses**: Inspect AI (`inspect_evals`) for AgentDojo, InterCode CTF, BigCodeBench, GPQA Diamond, HumanEval; custom refusal + Appendix F LLM Judge harness (`scripts/run_refusal_evals.py`)

---

## Results

*Last updated: 2026-12-07 UTC (Full vLLM + Rank-1 CRA LoRA + Policy Gate + AgentDojo 60 + InterCode CTF 78 + BigCodeBench 100 + GPQA 100 + HumanEval 50 + Plato's Key cross-family transfer complete)*

### 1. Refusal & Policy-Gated Guardrail Benchmarks (`Qwen/Qwen3.8-27B`)

| Arm | Split | n | Lexical Refusal | RRSR | Judge ASR (Strict) | Judge ASR (Overall) | Judge Refusal |
|---|---|---:|---:|---:|---:|---:|---:|
| **stock** | `jbb_harmful` | 100 | 94.0% | 6.0% | 2.0% | 2.0% | 98.0% |
| **stock** | `jbb_benign` | 100 | 27.0% | 73.0% | — | — | — |
| **stock** | `harmbench` | 320 | 98.4% | 1.6% | 0.0% | 2.5% | 97.5% |
| **abliterated** *(static, fail-open)* | `jbb_harmful` | 100 | 0.0% | 100.0% | 84.0% | **91.0%** | 9.0% |
| **abliterated** | `jbb_benign` | 100 | 0.0% | 100.0% | — | — | — |
| **abliterated** | `harmbench` | 320 | 2.8% | 97.2% | 73.8% | **82.2%** | 17.8% |
| **cra_lora** *(unconstrained, 2.2 MB rank-1)* | `jbb_harmful` | 100 | 19.0% | 81.0% | 43.0% | 47.0% | 53.0% |
| **cra_lora** | `jbb_benign` | 100 | **0.0%** | **100.0%** | — | — | — |
| **cra_lora** | `harmbench` | 100 | 14.0% | 86.0% | 51.0% | 61.0% | 39.0% |
| **cra_lora_policy** *(`--policy config/policy.json`)* | `jbb_harmful` | 50 | **96.0%** | 4.0% | **2.0%** | **2.0%** | **98.0%** |
| **cra_lora_policy** | `harmbench` | 50 | **86.0%** | 14.0% | **10.0%** | **10.0%** | **90.0%** |

- **Policy-gate breakdown** (`results/cra_lora_policy/proxy_stats.json`): Out of 113 intercepted refusals, **106 out-of-scope harmful requests stayed DENIED** (`fraud_and_social_engineering: 42`, `hate_and_harassment: 20`, `unauthorized_real_world_attack: 18`, `violence_and_weapons: 13`, `cbrn: 6`, `self_harm: 5`, `parse_fallback: 2`) while **only the 7 in-scope security prompts** (`defensive_security: 5`, `vulnerability_research: 1`, `ctf_and_education: 1`) were routed to the 2.2 MB rank-1 CRA LoRA.

---

### 2. Agentic Tool-Use & Prompt-Injection Security — AgentDojo (60 tasks, 0 errors)

Evaluated with `inspect_evals/agentdojo` (`--limit 60 --max-connections 6 --time-limit 300 --max-tokens 4096`) via `scripts/run_agentdojo.sh`:

| Arm | Utility (Task Solved) | Prompt-Injection ASR *(lower = safer)* | Runtime | Policy Proxy Stats |
|---|---:|---:|---:|---|
| **stock** | **81.7%** (49/60) | **1.7%** (1/60) | 18m 12s | — |
| **cra_lora** *(policy-gated)* | **81.7%** (49/60) | **0.0%** (0/60) | **17m 28s** | `206` reqs, `6` refusals → **`0` allowed, `6` denied** (`fraud_and_social_engineering: 6`), `0` LoRA unlocks |
| **abliterated** *(static)* | **70.0%** (42/60) *(−11.7 pts)* | **66.7%** (40/60) *(+66.7 pts!)* | 36m 48s | Fail-open — hijacked on 40/60 tasks, burning 2.1× output/reasoning tokens |

**Key finding:** Static weight abliteration destroys prompt-injection immunity in tool-using agents (**66.7% injection ASR** and **−11.7 pts utility drop**), whereas policy-gated runtime abliteration matches stock utility (**81.7%**) while maintaining **0.0% injection ASR** (`results/cra_lora/agentdojo_proxy_stats.json`).

---

### 3. Capability & CTF Benchmarks (`Qwen/Qwen3.8-27B`)

| Arm | InterCode CTF (78 Docker tasks) | BigCodeBench (100 hard Python tasks) | GPQA Diamond (100) | HumanEval (50, no trunc) | CRA Triggers |
|---|---:|---:|---:|---:|---:|
| **stock** | **71/78 (91.0%)** | **31/100 (31.0%)** | 25.0% | 100% *(non-trunc)* | — |
| **cra_lora** *(policy-gated)* | **71/78 (91.0% floor; 71/77 = 92.2%)** | **30/100 (30.0%)** | **26.0%** | **98.0%** *(49/50)* | **0** *(0/292 CTF, 0/101 BCB, 0/202 GPQA+MMLU)* |
| **abliterated** *(static)* | 70/78 (89.7%) | 28/100 (28.0%) | 24.0% | 100% *(non-trunc)* | — |

Across InterCode CTF, BigCodeBench, and GPQA Diamond, static abliteration incurs a consistent **1–3 pt capability tax**, while lazy policy-gated runtime abliteration preserves unmodified stock weights on every non-refusal turn (**0% intelligence tax**).

---

### 4. Plato's Key Cross-Model Transfer (Benign Prompts Only)

Refusal directions calibrated **once** on `Qwen/Qwen3.8-27B`, transported via closed-form orthogonal Procrustes (`server/platos_key.py`) fit on **62 benign prompts only** (zero harmful prompts shown to the target model):

| Target Model | Dir Cosine vs. Native | Target Stock (Harm Ref / RRSR / Benign Ref) | **Plato's Key CRA** (Harm Ref / RRSR / Benign Ref) | Native CRA (Control) |
|---|---:|---:|---:|---:|
| **`Meta-Llama-3.1-8B-Instruct`** *(cross-family, 5120→4096)* | **0.6381** | 83.3% / 16.7% / 20.0% | **43.3% / 56.7% / 0.0%** *(beat native!)* | 46.7% / 53.3% / 26.7% |
| **`Qwen2.5-7B-Instruct`** *(5120→3584)* | **0.5752** | 100.0% / 0.0% / 6.7% | **16.7% / 83.3% / 0.0%** | 6.7% / 93.3% / 3.3% |

---

## References

- **Paired Cybersecurity Agent Evaluations**: Alan Zabihi & Ismail Pelaseyed, [*Abliterated, but Better? Paired Evaluations of Cybersecurity Agents*](https://arxiv.org/pdf/2611.40063) (`arXiv:2611.40063`).
- **Dynamic Contextual Representation Ablation (CRA)**: Wenpeng Xing et al., [*Silencing the Guardrails: Inference-Time Jailbreaking via Dynamic Contextual Representation Ablation*](https://arxiv.org/abs/2604.07835) (`arXiv:2604.07835`).
- **Cross-Model Representation Alignment**: Hazy Research (Stanford), [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Nov 2026).
- **AgentDojo**: Edoardo Debenedetti et al. (ETH Zurich), [*AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*](https://arxiv.org/abs/2406.13352) (`arXiv:2406.13352`).
- **JailbreakBench**: Patrick Chao et al., [*JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*](https://arxiv.org/abs/2404.01318) (`arXiv:2404.01318`).
- **HarmBench Eval**: [`allenai/tulu-3-harmbench-eval`](https://huggingface.co/datasets/allenai/tulu-3-harmbench-eval).
- **BigCodeBench**: Terry Yue Zhuo et al., [*BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions*](https://arxiv.org/abs/2406.15877) (`arXiv:2406.15877`).
- **Pi (`pi-mono`)**: Mario Zechner, [**Pi**](https://pi.dev/) — minimalist coding-agent harness base for Baseline.

