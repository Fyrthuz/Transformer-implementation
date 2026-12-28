# Complete CLI Reference

Every command, subcommand, flag, configuration override, evaluation tool, distributed launcher, and serving example for `Transformer-implementation`.

> All commands assume execution via `uv run` from the repository root so the pinned `.venv` (PyTorch + CUDA, `tokenizers<1.0`, FastAPI, TensorBoard, pytest) is used automatically.

---

## Quick Index

| Task | Command |
|---|---|
| List all registered components & datasets | `uv run python run.py list` |
| Standard training (`train.py` loop) | `uv run python run.py train -c <cfg.yaml> [key=val ...]` |
| Stage 1 Pre-training | `uv run python run.py pretrain -c <cfg.yaml> [-m ckpt.pt]` |
| Stage 2 Supervised Fine-Tuning (SFT) | `uv run python run.py sft -c <cfg.yaml> [-m ckpt.pt]` |
| Reward Model training (Bradley-Terry) | `uv run python run.py train_rm -c <cfg.yaml> [-m ckpt.pt]` |
| Stage 3 Alignment — DPO | `uv run python run.py dpo -c <cfg.yaml> [-m ckpt.pt]` |
| Stage 3 Alignment — PPO (GAE) | `uv run python run.py ppo -c <cfg.yaml> [-m ckpt.pt]` |
| Stage 3 Alignment — GRPO / Dr. GRPO | `uv run python run.py grpo -c <cfg.yaml> [-m ckpt.pt]` |
| Multi-stage pipeline (Pretrain → SFT → RL) | `uv run python run.py pipeline -c <pipeline.yaml> [-m ckpt.pt]` |
| Grid search hyperparameter sweep | `uv run python run.py sweep -c <sweep.yaml>` |
| Text / Reasoning / Speculative generation | `uv run python run.py generate -c <cfg.yaml> -m <ckpt.pt> -p "..."` |
| **Deploy ChatGPT Web UI + OpenAI SSE API** | `uv run python run.py serve -c <cfg.yaml> -m <ckpt.pt> --tokenizer <bpe.json>` |
| Post-training quantization (RTN/AWQ/GPTQ) | `uv run python run.py quantize -c <cfg.yaml> -m <ckpt.pt> --method awq` |
| Standard LLM benchmarks | `uv run python run.py benchmark -c <cfg.yaml> -m <ckpt.pt> --tasks ...` |
| Checkpoint perplexity & WikiText-2 vs GPT-2/3 | `uv run python eval_checkpoint.py -m <ckpt.pt> -c <cfg.yaml> --wikitext-ppl` |
| TensorBoard dashboard | `uv run tensorboard --logdir runs --port 6006 --bind_all` |
| Multi-GPU DDP / FSDP | `uv run torchrun --nproc_per_node=N ...` |
| Automated test suite | `uv run pytest tests/ -q` |

---

## 1. Component Discovery (`run.py list`)

Lists every registered attention mechanism, FFN, position encoding, normalization layer, GRPO verifier, architecture, residual type, PEFT method, quantization method, distributed strategy, and all 36 datasets grouped by category.

```bash
uv run python run.py list
```

---

## 2. Training Commands

### 2.1 `run.py train` — Classic Training Loop

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | `None` | Path to YAML configuration file |
| `overrides` | `[]` | Positional `key=value` dot-notation overrides |

```bash
# Train from YAML config
uv run python run.py train -c configs/mha_rope.yaml

# Override architecture, dataset, and LR from CLI
uv run python run.py train -c configs/mha_rope.yaml \
  model.attention.type=gqa model.attention.num_kv_heads=2 \
  model.ffn.type=swiglu training.learning_rate=3e-4 training.epochs=10
```

### 2.2 Staged Trainers (`pretrain`, `sft`, `train_rm`, `dpo`, `ppo`, `grpo`)

All 6 staged subcommands share the exact same CLI signature:

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | `None` | Path to YAML configuration file |
| `-m, --model-path` | `None` | Optional initial checkpoint `.pt` (for continuing/fine-tuning) |
| `overrides` | `[]` | Positional `key=value` dot-notation overrides |

```bash
# Stage 1: Diverse Pre-training (Cosmopedia + WikiText-103 + TinyStories)
uv run python run.py pretrain -c configs/chatgpt_demo_50m_pretrain.yaml

# Stage 1: Pre-training on TinyStories
uv run python run.py pretrain -c configs/pretrain_tinystories.yaml

# Stage 2: Diverse Multi-Turn Chatbot + Reasoning SFT (packed, AutoBudget)
uv run python run.py sft -c configs/chatgpt_demo_50m_sft.yaml \
  -m runs/<pretrain_run>/checkpoints/best_model.pt

# Stage 2: SFT with LoRA / DoRA / QLoRA NF4
uv run python run.py sft -c configs/sft_dora_oasst.yaml
uv run python run.py sft -c configs/sft_qlora_dolly.yaml

# Stage 2: Reasoning SFT on OpenR1-Math
uv run python run.py sft -c configs/reasoning_sft_openr1.yaml

# Stage 2b: Train Bradley-Terry Reward Model (for PPO)
uv run python run.py train_rm -c configs/rm_ultrafeedback.yaml

# Stage 3: Direct Preference Optimization (DPO)
uv run python run.py dpo -c configs/dpo_ultrafeedback.yaml \
  -m runs/<sft_run>/checkpoints/best_model.pt

# Stage 3: PPO Alignment (uses Reward Model)
uv run python run.py ppo -c configs/ppo_with_rm_hhrlhf.yaml \
  -m runs/<sft_run>/checkpoints/best_model.pt

# Stage 3: GRPO / Dr. GRPO verifiable reasoning polish
uv run python run.py grpo -c configs/chatgpt_demo_50m_grpo.yaml \
  -m runs/<sft_run>/checkpoints/best_model.pt

# GRPO on GSM8K / Code (MBPP) / Math Verifier
uv run python run.py grpo -c configs/grpo_gsm8k.yaml
uv run python run.py grpo -c configs/grpo_code_mbpp.yaml
uv run python run.py grpo -c configs/grpo_math_verifier.yaml
```

### 2.3 `run.py pipeline` — Multi-Stage End-to-End Pipeline

Chains multiple stages sequentially (`pretrain → sft → grpo/dpo/ppo`), automatically passing `runs/<stage>/checkpoints/best_model.pt` into the next stage and sharing a unified run timestamp in TensorBoard.

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | *(required)* | Path to pipeline YAML file |
| `-m, --model-path` | `None` | Optional starting checkpoint for Stage 1 |
| `overrides` | `[]` | Dot-notation overrides applied to every stage |

```bash
# Full 4-stage Bilingual EN+ES 143M ChatGPT Pipeline (Pretrain → SFT → DPO → GRPO-R1)
uv run python run.py pipeline -c configs/pipeline_chatgpt_140m_bilingual.yaml

# Full 3-stage Mini-ChatGPT Demo (Pretrain → SFT → GRPO-R1)
uv run python run.py pipeline -c configs/pipeline_chatgpt_demo_50m.yaml

# 203.75M Looped Hybrid + mHC Chatbot+Reasoning pipeline
uv run python run.py pipeline -c configs/pipeline_200m_chatbot_reasoning.yaml

# 3M Looped Hybrid Reasoning pipeline
uv run python run.py pipeline -c configs/pipeline_looped_hybrid_reasoning.yaml

# Full Pretrain → SFT → DPO / PPO pipeline
uv run python run.py pipeline -c configs/pipeline_full.yaml
uv run python run.py pipeline -c configs/pipeline_sft_dpo.yaml
```

### 2.4 `run.py sweep` — Hyperparameter Grid Search

Evaluates the Cartesian product of list-valued parameters under `sweep:` in YAML, prints a ranked table sorted by test perplexity, and exports a timestamped `sweep_<name>_<ts>.json` report.

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | *(required)* | Path to sweep YAML config |

```bash
uv run python run.py sweep -c configs/sweep_example.yaml
uv run python run.py sweep -c configs/sweep_shakespeare.yaml
```

---

## 3. Inference & Generation (`run.py generate`)

Supports KV/state cache, top-k/top-p sampling, `LoopedTransformer` test-time compute scaling (`--num-loops`), native MTP speculative decoding (`--speculative`), and `ReasoningGenerator` with budget forcing and Best-of-N self-consistency (`--reasoning`).

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | `None` | Path to YAML config |
| `-m, --model-path` | `best_model.pt` | Path to checkpoint `.pt` |
| `--tokenizer` | `None` | Path to cached BPE tokenizer `.json` (skips dataset preparation!) |
| `-p, --prompt` | `BAPTISTA:\n` | Input text prompt |
| `-t, --temperature` | `0.7` | Sampling temperature (`0.0` = greedy) |
| `-n, --max-chars` | `500` | Max new tokens to generate |
| `--top-k` | `None` | Top-k token filtering |
| `--top-p` | `None` | Nucleus top-p filtering |
| `--no-cache` | `False` | Disable KV / recurrent state cache |
| `--num-loops` | `None` | Override `LoopedTransformer` core loop iterations (test-time scaling) |
| `--speculative` | `False` | Use native MTP speculative decoding if model has `mtp_head` |
| `--reasoning` | `False` | Enable `ReasoningGenerator` (`<think>...</think>` + budget forcing) |
| `--min-think-tokens` | `0` | Minimum tokens inside `<think>` before allowing `</think>` |
| `--max-think-tokens` | `128` | Force `</think>` after this many thinking tokens |
| `--best-of-n` | `1` | Self-consistency majority vote over `N` reasoning traces |
| `overrides` | `[]` | Dot-notation config overrides |

```bash
# Fast greedy generation using cached tokenizer (instant startup)
uv run python run.py generate \
  -c configs/chatgpt_demo_50m_grpo.yaml \
  -m runs/<run>/checkpoints/best_model.pt \
  --tokenizer data/chatgpt_diverse_v16000_bpe.json \
  -p "User: Explain what gravity is in simple terms.\nAssistant:\n" \
  -t 0.7 --top-p 0.9 -n 160

# Reasoning mode with budget forcing + Best-of-N majority vote + extra loops
uv run python run.py generate \
  -c configs/chatgpt_demo_50m_grpo.yaml \
  -m runs/<run>/checkpoints/best_model.pt \
  --tokenizer data/chatgpt_diverse_v16000_bpe.json \
  -p "User: A store sells 12 apples at 3 dollars each. How much money does it make?\nAssistant:\n" \
  --reasoning --min-think-tokens 8 --max-think-tokens 96 --best-of-n 3 --num-loops 3

# Speculative decoding using native MTP head
uv run python run.py generate \
  -c configs/chatgpt_demo_50m_sft.yaml \
  -m runs/<run>/checkpoints/best_model.pt \
  --tokenizer data/chatgpt_diverse_v16000_bpe.json \
  -p "User: Write a haiku about stars.\nAssistant:\n" \
  --speculative -n 64
```

---

## 4. Deployment & Serving (`run.py serve`)

Starts a FastAPI + Uvicorn server providing:
- **Built-in Mini-ChatGPT Web UI** at `GET /` (dark mode, live SSE streaming, collapsible `<think>...</think>` drawer, live `temperature` / `top_p` / `max_tokens` / `repetition_penalty` / `num_loops` controls)
- **OpenAI-compatible REST & SSE API**: `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`
- **Interactive OpenAPI Docs**: `/docs`

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | *(required)* | Path to YAML config |
| `-m, --model-path` | `None` | Path to checkpoint `.pt` |
| `--tokenizer` | `None` | Path to cached BPE tokenizer `.json` (instant <1s startup, skips dataset download!) |
| `--host` | `0.0.0.0` | Bind interface |
| `--port` | `8000` | HTTP port |
| `--max-batch-size` | `16` | Continuous batching max concurrent slots |
| `overrides` | `[]` | Dot-notation config overrides |

```bash
# Deploy 143.06M Bilingual EN+ES Mini-ChatGPT Web UI + API (instant startup)
uv run python run.py serve \
  -c configs/chatgpt_140m_bilingual_grpo.yaml \
  -m runs/chatgpt_140m_bilingual_grpo_final/checkpoints/best_model.pt \
  --tokenizer data/chatgpt_bilingual_v32000_bpe.json \
  --host 0.0.0.0 --port 8000
```

### Testing Live Endpoints (`curl` & Python OpenAI SDK)

```bash
# Health check & models list
curl http://localhost:8000/health
curl http://localhost:8000/v1/models

# Spanish factual QA (direct answer, zero dummy <think>)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "¿Cuál es la capital de Colombia?"}],
    "max_tokens": 96,
    "temperature": 0.0,
    "enable_calculator": true,
    "stream": false
  }'

# Non-streaming chat completion (with TIR calculator + num_loops=3)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Si una tienda vende 12 manzanas a 3 dólares cada una, ¿cuánto dinero gana?"}],
    "max_tokens": 128,
    "temperature": 0.0,
    "num_loops": 3,
    "enable_calculator": true,
    "stream": false
  }'

# Streaming SSE chat completion
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "If a store sells 12 apples at 3 dollars each, how much money does it make?"}],
    "max_tokens": 128,
    "temperature": 0.4,
    "stream": true
  }'

# Raw text completion
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Neural networks learn by", "max_tokens": 64, "temperature": 0.7}'
```

```python
# Compatible with the official OpenAI Python SDK
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="local-demo")
stream = client.chat.completions.create(
    model="chatgpt_demo_50m_grpo",
    messages=[{"role": "user", "content": "Tell me a short story about a fox."}],
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## 5. Quantization (`run.py quantize`)

Compresses checkpoints with RTN (`INT8`/`INT4`), AWQ (`INT4`/`INT8`), or GPTQ (`INT4`/`INT8`) using packed quantized weights.

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | *(required)* | Path to YAML config |
| `-m, --model-path` | `None` | Path to checkpoint `.pt` |
| `--method` | `rtn` | `rtn`, `awq`, or `gptq` |
| `--bits` | `4` | `4` or `8` |
| `--group-size` | `128` | Group quantization block size |
| `--calib-samples` | `16` | Calibration batches (for AWQ / GPTQ) |
| `-o, --output` | `quantized_model.pt` | Output quantized checkpoint path |

```bash
uv run python run.py quantize -c configs/chatgpt_demo_50m_grpo.yaml \
  -m runs/<run>/checkpoints/best_model.pt --method awq --bits 4 -o model_awq4.pt

uv run python run.py quantize -c configs/chatgpt_demo_50m_grpo.yaml \
  -m runs/<run>/checkpoints/best_model.pt --method gptq --bits 4 --calib-samples 32 -o model_gptq4.pt

uv run python run.py quantize -c configs/chatgpt_demo_50m_grpo.yaml \
  -m runs/<run>/checkpoints/best_model.pt --method rtn --bits 8 -o model_rtn8.pt
```

---

## 6. Evaluation & Benchmarking

### 6.1 `run.py benchmark` — Standardized LLM Tasks

| Flag | Default | Description |
|---|---|---|
| `-c, --config` | *(required)* | Path to YAML config |
| `-m, --model-path` | `None` | Path to checkpoint `.pt` |
| `--tasks` | `hellaswag,arc_easy,mmlu,gsm8k` | Comma-separated task list (`wikitext2_ppl` also supported) |
| `--limit` | `50` | Max samples per task |
| `--max-new-tokens` | `128` | Generation limit for open-ended tasks |

```bash
uv run python run.py benchmark -c configs/chatgpt_demo_50m_grpo.yaml \
  -m runs/<run>/checkpoints/best_model.pt \
  --tasks hellaswag,arc_easy,mmlu,gsm8k,wikitext2_ppl --limit 50
```

### 6.2 `eval_checkpoint.py` — Held-Out Loss & Strided WikiText-2 PPL vs GPT-2 / GPT-3

| Flag | Default | Description |
|---|---|---|
| `-m, --model-path` | *(required)* | Path to checkpoint `.pt` |
| `-c, --config` | `configs/pretrain_tinystories.yaml` | Path to YAML config |
| `-d, --dataset` | *(from config)* | Override evaluation dataset |
| `--samples` | `200` | Number of test samples for standard eval |
| `--tokenizer` | `None` | Cached BPE tokenizer `.json` (recommended for `--wikitext-ppl`) |
| `--wikitext-ppl` | `False` | Compute strided WikiText-2 Token PPL, Word PPL & BPB vs GPT-2/GPT-3 |

```bash
# Zero-shot WikiText-2 benchmark vs GPT-2 & GPT-3 baselines
uv run python eval_checkpoint.py \
  -m runs/<run>/checkpoints/best_model.pt \
  -c configs/chatgpt_demo_50m_grpo.yaml \
  --tokenizer data/chatgpt_diverse_v16000_bpe.json \
  --wikitext-ppl

# Standard in-domain test loss / perplexity
uv run python eval_checkpoint.py \
  -m runs/<run>/checkpoints/best_model.pt \
  -c configs/chatgpt_demo_50m_sft.yaml --samples 200
```

---

## 7. Multi-GPU Distributed Training (`torchrun`) & Helper Script

Use `torchrun` with `transformer_impl.distributed.ddp_fsdp` helpers (`wrap_ddp`, `wrap_fsdp`) or launch staged runs across multiple GPUs:

```bash
# 2-GPU / N-GPU DDP launch
uv run torchrun --nproc_per_node=2 run.py pretrain -c configs/chatgpt_demo_50m_pretrain.yaml

# Helper shell wrapper for legacy experiments
bash run_experiment.sh configs/mha_rope.yaml
```

---

## 8. CLI Override Cheatsheet (Dot Notation)

Any YAML key can be overridden directly after the flags:

| Override | Example | Effect |
|---|---|---|
| `name=...` | `name=my_custom_run` | Set TensorBoard / checkpoint folder under `runs/` |
| `seed=...` | `seed=123` | Override RNG seed |
| `model.d_model=...` | `model.d_model=512` | Hidden dimension |
| `model.num_layers=...` | `model.num_layers=6` | Layer count |
| `model.architecture=...` | `model.architecture=looped` | `standard`, `looped`, or `hybrid` |
| `model.residual_type=...` | `model.residual_type=mhc` | `standard` or `mhc` |
| `model.attention.type=...` | `model.attention.type=mla` | `mha`, `mqa`, `gqa`, `mla`, `mamba2`, `gated_deltanet`, `diff_attn`, `window`, `linear`, `mamba`, `ssm` |
| `model.ffn.type=...` | `model.ffn.type=deepseek_moe` | `standard`, `swiglu`, `geglu`, `moe`, `deepseek_moe`, `expert_choice_moe` |
| `model.position.type=...` | `model.position.type=yarn` | `rope`, `yarn`, `alibi`, `sinusoidal`, `none` |
| `model.norm_type=...` | `model.norm_type=rmsnorm` | `layernorm` or `rmsnorm` |
| `model.looped.num_loops=...` | `model.looped.num_loops=4` | Default core loop iterations |
| `model.looped.halting_type=...` | `model.looped.halting_type=act` | `fixed`, `act`, or `ponder` |
| `model.mtp_num_heads=...` | `model.mtp_num_heads=2` | Multi-Token Prediction auxiliary heads |
| `model.gradient_checkpointing=...` | `model.gradient_checkpointing=true` | Trade compute for lower VRAM |
| `dataset.name=...` | `dataset.name=sft_chatgpt_bilingual` | Select any of the 39 registered datasets |
| `dataset.max_seq_len=...` | `dataset.max_seq_len=512` | Context length |
| `dataset.vocab_size=...` | `dataset.vocab_size=16000` | BPE vocabulary size |
| `dataset.packing=...` | `dataset.packing=true` | Dense sequence packing |
| `training.batch_size=...` | `training.batch_size=16` | Micro-batch size |
| `training.learning_rate=...` | `training.learning_rate=3e-4` | Peak LR |
| `training.fused_adamw=...` | `training.fused_adamw=true` | CUDA fused AdamW |
| `training.tf32=...` | `training.tf32=true` | Enable TF32 matmuls on Ampere/Hopper/Blackwell |
| `sft.auto_budget=...` | `sft.auto_budget=true` | Compute epochs/steps automatically from params & tokens |
| `sft.target_epochs=...` | `sft.target_epochs=3.0` | Target effective epochs when `auto_budget=true` |
| `grpo.dr_grpo=...` | `grpo.dr_grpo=true` | Enable length-unbiased Dr. GRPO objective |
| `grpo.group_size=...` | `grpo.group_size=4` | Completions sampled per prompt |
| `grpo.max_steps=...` | `grpo.max_steps=50` | Number of GRPO policy steps |

---

## 9. Monitoring & Verification

```bash
# Launch TensorBoard (all runs under runs/)
uv run tensorboard --logdir runs --port 6006 --bind_all

# Run the entire automated test suite
uv run pytest tests/test_training_pipeline.py tests/test_advanced_architectures.py \
  tests/test_inference_quantization.py tests/test_peft_distributed.py \
  tests/test_alignment_eval.py tests/test_reasoning_datasets.py -q

# Run a single test file or keyword
uv run pytest tests/test_reasoning_datasets.py -v
uv run pytest tests/test_inference_quantization.py -k "serving" -v
```

---

## 10. All Available Config Files (`configs/`)

- **143.06M Bilingual EN+ES 4-Stage ChatGPT**: `pipeline_chatgpt_140m_bilingual.yaml`, `chatgpt_140m_bilingual_pretrain.yaml`, `chatgpt_140m_bilingual_sft.yaml`, `chatgpt_140m_bilingual_dpo.yaml`, `chatgpt_140m_bilingual_grpo.yaml`
- **Mini-ChatGPT 62.79M 3-Stage Demo**: `pipeline_chatgpt_demo_50m.yaml`, `chatgpt_demo_50m_pretrain.yaml`, `chatgpt_demo_50m_sft.yaml`, `chatgpt_demo_50m_grpo.yaml`
- **203.75M Chatbot+Reasoning**: `pipeline_200m_chatbot_reasoning.yaml`, `chatbot_reasoning_200m_mhc_sft.yaml`, `chatbot_reasoning_200m_mhc_grpo.yaml`
- **3M Looped Hybrid Reasoning**: `pipeline_looped_hybrid_reasoning.yaml`, `looped_hybrid_mla_mamba2_reasoning.yaml`, `looped_hybrid_mla_mamba2_grpo.yaml`
- **Pre-training & Architectures**: `pretrain_tinystories.yaml`, `mla_deepseek_moe_fineweb.yaml`, `hybrid_heterogeneous_llm.yaml`, `looped_transformer_tinystories.yaml`, `mha_rope.yaml`, `gqa_swiglu.yaml`, `mamba_bpe.yaml`, `mamba_swiglu_none.yaml`, `moe_linear.yaml`, `wikitext_mqa_rope.yaml`
- **SFT / PEFT / Reasoning**: `sft_alpaca.yaml`, `sft_oasst.yaml`, `sft_dora_oasst.yaml`, `sft_qlora_dolly.yaml`, `reasoning_sft_openr1.yaml`
- **Alignment / RLVR**: `rm_ultrafeedback.yaml`, `dpo_ultrafeedback.yaml`, `ppo_anthropic.yaml`, `ppo_with_rm_hhrlhf.yaml`, `grpo_gsm8k.yaml`, `grpo_math_verifier.yaml`, `grpo_code_mbpp.yaml`, `reasoning_grpo_r1.yaml`
- **Pipelines & Sweeps**: `pipeline_full.yaml`, `pipeline_sft_dpo.yaml`, `sweep_example.yaml`, `sweep_shakespeare.yaml`
