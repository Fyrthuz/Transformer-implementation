# Inference, Quantization, PEFT, Distributed, Alignment & Serving

## 1. Unified KV-Cache & FlashAttention (SDPA)
- `transformer_impl/attention/sdpa.py`: wraps `torch.nn.functional.scaled_dot_product_attention` (dispatches FlashAttention-2 / cuDNN on CUDA) with a deterministic manual fallback (`use_flash_attention: false`).
- `transformer_impl/inference/kv_cache.py`:
  - `StandardKVCache` (MHA, MQA, GQA, DiffAttn)
  - `LatentKVCache` (MLA compressed `(c_kv, k_pe)`)
  - `SlidingWindowKVCache` (bounded window buffer)
  - `RecurrentStateCache` (Mamba, Mamba-2, SSM, Gated DeltaNet, Linear)
  - `ModelCache` (supports `crop()`, `select_batch()`, `reset()`, and nested loop caches for LoopedTransformer)
- `model.generate(..., use_cache=True, top_k=..., top_p=..., repetition_penalty=..., num_loops=...)`.

## 2. Speculative Decoding
`transformer_impl/inference/speculative.py`:
- Exact rejection sampling (Leviathan et al.) with KV-cache cropping.
- Supports both an external smaller `draft_model` and native **MTP heads** (`draft_model=None`).
```bash
python run.py generate -c configs/mla_deepseek_moe_fineweb.yaml -m ckpt.pt -p "Once upon a time" --speculative
```

## 3. Continuous Batching, Tool-Integrated Reasoning (TIR), Web UI & OpenAI-Compatible Serving API
- `transformer_impl/inference/calculator.py`: safe AST-based symbolic arithmetic evaluator (`safe_eval_math_expr`, zero `eval()`, magnitude/exponent caps, div-by-zero protection).
- `transformer_impl/inference/engine.py`: thread-safe (`threading.Lock`) iteration-level `InferenceEngine` with automatic stream cleanup on disconnect, clean incremental UTF-8/ByteLevel BPE delta streaming, `<eos>`/`<pad>` suppression, and optional **TIR Symbolic Calculator (`enable_calculator=True`)** detecting `<<expr=` and injecting exact `{val}>>` tokens straight into the KV/state cache & SSE stream.
- `transformer_impl/serving/server.py`: FastAPI REST server exposing:
  - `GET /` — Built-in dark-mode **Mini-ChatGPT Web UI** (live SSE streaming, collapsible `<think>...</think>` reasoning drawer, live sliders for `temperature`, `top_p`, `max_tokens`, `repetition_penalty`, `num_loops`, and **Symbolic Calculator (TIR)** toggle + bilingual EN/ES quick chips)
  - `GET /favicon.ico` (`204`), `GET /health`, `GET /v1/models`, `GET /docs`
  - `POST /v1/completions` and `POST /v1/chat/completions` (accept `enable_calculator: bool`, `num_loops: int`, `stream: bool`, headers `Cache-Control: no-cache`, `X-Accel-Buffering: no`)
- `--tokenizer <path.json>` skips dataset loading for instant (<1s) startup on both `run.py serve` and `run.py generate`.
```bash
uv run python run.py serve \
  -c configs/chatgpt_140m_bilingual_grpo.yaml \
  -m runs/chatgpt_140m_bilingual_grpo_final/checkpoints/best_model.pt \
  --tokenizer data/chatgpt_bilingual_v32000_bpe.json \
  --host 0.0.0.0 --port 8000
```
Ver ejemplos completos de `curl`, Python OpenAI SDK y todos los flags en [CLI Reference](cli_reference.md).

## 4. Quantization (`transformer_impl/quantization/`)
- `QuantizedLinear`: weight-only INT8 (`int8`) and packed group-wise INT4 (`uint8`, two 4-bit weights per byte).
- Methods: **RTN** (`rtn`), **AWQ** (`awq`, activation-aware channel scaling), **GPTQ** (`gptq`, Hessian-inverse Cholesky block error compensation).
```bash
python run.py quantize -c configs/gqa_swiglu.yaml -m ckpt.pt --method awq --bits 4 --group-size 128 -o model_awq4.pt
```

## 5. PEFT: LoRA, DoRA & QLoRA (`transformer_impl/peft/`)
- Pure-PyTorch `LoRALinear`, `DoRALinear` (magnitude/direction decomposition), and `QLoRALinear` (frozen NF4 4-bit base + trainable LoRA adapters).
- Enable via `peft:` in YAML (see `configs/sft_qlora_dolly.yaml`, `configs/sft_dora_oasst.yaml`).
- Supports `merge_peft()`, `unmerge_peft()`, `save_peft_adapter()`, `load_peft_adapter()`.

## 6. Distributed Training (`transformer_impl/distributed/`)
- **DDP & FSDP** (`ddp_fsdp.py`): auto-detects `torchrun` (`WORLD_SIZE > 1`), `DistributedSampler`, auto-wrap policy on `TransformerBlock`, `reduce_mean`.
- **Tensor Parallelism** (`tensor_parallel.py`): Megatron-LM `ColumnParallelLinear`, `RowParallelLinear`, differentiable autograd collectives, `parallelize_model_tp(model)`.
- **Pipeline Parallelism** (`pipeline_parallel.py`): `partition_model_into_stages`, `run_gpipe_schedule`, `run_1f1b_schedule`.

## 7. Real Alignment: Reward Model (PPO) & Verifiers (GRPO)
- **Reward Model** (`transformer_impl/reward_model.py`, `losses/rm_loss.py`, `trainers/reward_model.py`): Bradley-Terry pairwise preference loss, saves `best_reward_model.pt`.
```bash
python run.py train_rm -c configs/rm_ultrafeedback.yaml -m sft_ckpt.pt
python run.py ppo -c configs/ppo_with_rm_hhrlhf.yaml -m sft_ckpt.pt
```
- **GRPO Verifiers** (`transformer_impl/verifiers/`):
  - `math`: `\boxed{}`, `####`, fractions, optional `sympy` symbolic equivalence with pure-Python `Fraction` fallback.
  - `process_math`: dense step-level reward (`0.55` final answer + `0.45` fraction of correct intermediate `<<expr=val>>` and `a op b = c` equations inside `<think>...</think>`).
  - `code`: isolated subprocess (`python -I`) with timeout + `RLIMIT_CPU`/`RLIMIT_AS` caps for MBPP.
  - `format`: `<think>...</think>` / `<thinking>...</thinking>` + answer formatting.
  - `composite`: weighted combination of registered verifiers.
  - `DPOTrainer`: detached `ref_model` copy, `bf16` autocast, pad-masked sequence log-probs, and `DPO/*` + `Eval/DPO_Eval*` TensorBoard scalars.
  - Fixed `GRPOTrainer._generate_group()` to expand prompts to true `group_size` completions using KV-cache.

## 8. Benchmarks & Reasoning Inference (`transformer_impl/eval/`, `inference/reasoning.py`)
- `ReasoningGenerator`: s1-style **budget forcing** (`min_think_tokens` / `max_think_tokens`), latent `num_loops` scaling for LoopedTransformer, and **Best-of-N / Self-Consistency** majority voting (`run.py generate --reasoning --best-of-n N`).
- `BenchmarkEvaluator`:
  - Log-likelihood MC (`hellaswag`, `arc_easy`, `arc_challenge`, `piqa`, `mmlu`) and generative `pass@1` (`gsm8k`, `mbpp`).
  - Strided sliding-window perplexity (`wikitext2_ppl`, `wikitext103_ppl`) returning **Token NLL**, **Token PPL**, **Word-level PPL**, and **Bits-Per-Byte (BPB)** alongside published GPT-2/GPT-3 references (`eval_checkpoint.py --wikitext-ppl`).
- `TransformerLMEvalWrapper`: adapter compatible with `lm-eval-harness`.
- **GRPO-R1 note**: on-policy surrogate loss scalar is mathematically `~0.0` (while gradients remain active); track `GRPO/MeanReward`, `GRPO/PassRate`, `GRPO/FormatRate`, `GRPO/KL`, and held-out `Eval/Loss` / `Eval/Perplexity`.
```bash
python run.py benchmark -c configs/gqa_swiglu.yaml -m ckpt.pt --tasks hellaswag,arc_easy,mmlu,gsm8k --limit 100
python eval_checkpoint.py -m ckpt.pt -c configs/chatbot_reasoning_200m_mhc_sft.yaml --wikitext-ppl
```
