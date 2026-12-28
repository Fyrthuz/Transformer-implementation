# Transformer Experiment — Modular LLM Research & Training Framework

Modular **decoder-only Transformer** (PyTorch) with **13 attention/sequence mechanisms**, **6 FFN/MoE variants**, **5 positional encodings**, **2 normalization layers**, **LoopedTransformer**, **mHC Hyper-Connections**, **Multi-Token Prediction**, **heterogeneous per-layer LLMs**, **FlashAttention (SDPA)**, **unified KV-cache**, **Speculative Decoding**, **Continuous Batching + OpenAI-compatible Serving API**, **RTN/AWQ/GPTQ quantization**, **LoRA/DoRA/QLoRA (NF4)**, **DDP/FSDP/TP/PP**, **Reward Model + PPO (GAE)**, **GRPO with sandboxed Math/Code verifiers**, and **Benchmark Evaluation**.

## Quick Start

```bash
uv sync --extra dev --extra serving   # or: pip install -r requirements.txt
./run_experiment.sh list              # list all registered components
uv run pytest -q                      # run full test suite
./run_experiment.sh train -c configs/pretrain_tinystories.yaml
./run_experiment.sh sweep -c configs/sweep_shakespeare.yaml   # 108 combos
```

## CLI Subcommands

| Subcommand | Description |
|------------|-------------|
| `train -c <yaml> [overrides...]` | Classic training loop |
| `generate -c <yaml> -m <model.pt> --tokenizer <bpe.json> -p <prompt>` | Text / reasoning / speculative generation (`--top-k`, `--top-p`, `--num-loops`, `--speculative`, `--reasoning`, `--best-of-n`) |
| `sweep -c <sweep.yaml>` | Grid search |
| `pretrain -c <yaml>` | Pre-training from scratch (supports MTP + DeepSeekMoE bias updates) |
| `sft -c <yaml> -m <model.pt>` | Supervised fine-tuning (supports `peft:` LoRA/DoRA/QLoRA, Packing & AutoBudget) |
| `train_rm -c <yaml> -m <model.pt>` | Train a Bradley-Terry Reward Model for PPO |
| `dpo -c <yaml> -m <model.pt>` | Direct Preference Optimization |
| `ppo -c <yaml> -m <model.pt>` | PPO alignment with trained RM (`ppo.reward_model_path`) + GAE |
| `grpo -c <yaml> -m <model.pt>` | GRPO / Dr. GRPO reasoning with pluggable verifiers (`math`, `code`, `format`, `composite`) |
| `pipeline -c <pipeline.yaml>` | Multi-stage pipeline (`pretrain → sft → grpo/dpo/ppo`) |
| `quantize -c <yaml> -m <model.pt> --method rtn\|awq\|gptq --bits 4\|8 -o <out.pt>` | Weight-only quantization |
| `serve -c <yaml> -m <model.pt> --tokenizer <bpe.json> --host 0.0.0.0 --port 8000` | **Mini-ChatGPT Web UI (`GET /`)** + OpenAI-compatible SSE API (`/v1/chat/completions`) |
| `benchmark -c <yaml> -m <model.pt> --tasks hellaswag,arc_easy,mmlu,gsm8k` | Zero-shot & generative benchmarks |
| `list` | List all registered attentions, FFNs, positions, norms, verifiers, datasets |

> Ver todos los flags, overrides y ejemplos en [CLI Reference](docs/cli_reference.md).

## Component Registries

- **Attention / Sequence (13)**: `mha`, `mqa`, `gqa`, `mla`, `diff_attn`, `linear`, `window`, `dilated`, `global_local`, `mamba`, `mamba2`, `ssm`, `gated_deltanet`
- **FFN / MoE (6)**: `standard`, `swiglu`, `gated`, `moe` (vectorized + SwiGLU/z-loss), `deepseek_moe` (shared experts + aux-loss-free), `expert_choice_moe`
- **Position (5)**: `sinusoidal`, `rope` (Q/K cache + offset), `yarn` (NTK-by-parts), `alibi`, `none`
- **Norms (2)**: `layernorm`, `rmsnorm` (plus `norm_placement: pre|post|sandwich` and `qk_norm: true`)
- **Topologies**: `standard`, `looped` (`fixed` | `act` | `ponder` + test-time compute scaling), `hybrid` (`model.layer_pattern`), `residual_type: mhc` (Sinkhorn-Knopp), `mtp_num_heads > 0`
- **Verifiers (6)**: `exact_match`, `math`, `process_math` (step-level dense reward), `code` (sandboxed subprocess), `format`, `composite`
- **PEFT**: `lora`, `dora`, `qlora` (NF4 pure PyTorch)
- **Quantization**: `rtn` (INT8/INT4), `awq`, `gptq`
- **Distributed**: `ddp`, `fsdp`, `tp`, `pp` (`gpipe` | `1f1b`)
- **Datasets (39)**:
  - *Pre-training (14)*: `pretrain_chatgpt_bilingual` (EN+ES FineWeb-Edu + Wiki EN/ES + Cosmopedia + WT-103, 32K digit-BPE), `pretrain_diverse` (Cosmopedia + WikiText-103 + TinyStories, 100% dense), `tinyshakespeare`, `wikitext2`, `wikitext103`, `tinystories`, `fineweb`, `openwebtext`, `cosmopedia`, `smollm_corpus`, `pg19`, `c4_en`, `wikipedia`, `the_stack_smol`
  - *SFT / Chat / Code (9)*: `sft_chatgpt_bilingual` (EN+ES UltraChat + Alpaca-ES + OASST1 + Dolly + World Fact QA + TIR math curriculum), `chatbot_diverse` (UltraChat + Alpaca + Dolly + GSM8K + Synth, shared BPE), `alpaca_cleaned`, `oasst1`, `dolly`, `ultrachat`, `slimorca`, `openhermes`, `codealpaca`
  - *Reasoning / CoT (11)*: `chatbot_reasoning` (packed chat+CoT), `reasoning_synth`, `gsm8k`, `gsm8k_cot`, `math`, `mbpp`, `openr1_math`, `bespoke_stratos`, `metamathqa`, `numina_math`, `orca_math`
  - *Alignment / Preference (5)*: `dpo_chatgpt_bilingual` (UltraFeedback, shared 32K digit-BPE), `ultrafeedback`, `hh_rlhf`, `orca_dpo`, `helpsteer2`
- **Reasoning & Scaling Stack**: atomic `<think>`/`</think>` tokens, `ReasoningGenerator` (s1-style **budget forcing** + **Best-of-N / Self-Consistency** + latent `num_loops` scaling), **Dr. GRPO** (`dr_grpo: true`), **AutoBudget** (`tokens_per_param` / `target_epochs`), 3D batched zero-sync **DeepSeekMoE**, `bf16` **Mamba-2 SSD**, `fused AdamW`, `TF32`, **sequence packing**, and WikiText-2 **Word-PPL / BPB** evaluation vs. GPT-2/GPT-3.

## New Example Configs

| Config | Highlights | Dataset |
|--------|------------|---------|
| `configs/pipeline_chatgpt_140m_bilingual.yaml` | **143.06M (`105.31M` act.)** EN+ES 4-stage ChatGPT (`Pretrain → SFT → DPO → GRPO-R1`, 32K digit-BPE, TIR, `process_math`) | `*_chatgpt_bilingual` |
| `configs/pipeline_chatgpt_demo_50m.yaml` | **62.79M (`43.92M` act.)** 3-stage Mini-ChatGPT (`Pretrain → SFT → GRPO-R1`, shared 16K BPE) | `pretrain_diverse` + `chatbot_diverse` |
| `configs/mla_deepseek_moe_fineweb.yaml` | MLA + DeepSeekMoE (aux-loss-free) + YaRN + RMSNorm + MTP | `fineweb` |
| `configs/looped_transformer_tinystories.yaml` | LoopedTransformer (ACT) + GQA + QK-Norm + SwiGLU + RoPE | `tinystories` |
| `configs/hybrid_heterogeneous_llm.yaml` | 6-layer `layer_pattern` (`mamba2`, `gated_deltanet`, `window`, `diff_attn`, `mla`) + `mhc` + MTP | `wikitext103` |
| `configs/pipeline_200m_chatbot_reasoning.yaml` | **203.75M** Looped Hybrid (`Mamba-2` + `MLA` + `DeepSeekMoE` + `ACT ×3` + `MTP`) + `mHC ×4` + Packing + AutoBudget | `chatbot_reasoning` |
| `configs/pipeline_looped_hybrid_reasoning.yaml` | 2-stage SFT → GRPO-R1 Looped Hybrid (`Mamba-2` + `MLA` + `DeepSeekMoE` + `ACT` + `MTP`) | `reasoning_synth` |
| `configs/reasoning_sft_openr1.yaml` | Looped Hybrid Mamba-2 + MLA reasoning SFT | `openr1_math` |
| `configs/reasoning_grpo_r1.yaml` | Dr. GRPO-R1 with composite `math` + `format` verifier | `gsm8k_cot` |
| `configs/sft_qlora_dolly.yaml` | SFT with QLoRA NF4 | `dolly` |
| `configs/sft_dora_oasst.yaml` | SFT with DoRA + MLA | `oasst1` |
| `configs/rm_ultrafeedback.yaml` | Bradley-Terry Reward Model | `ultrafeedback` |
| `configs/ppo_with_rm_hhrlhf.yaml` | PPO with trained RM + GAE | `hh_rlhf` |
| `configs/grpo_math_verifier.yaml` | GRPO with composite `math` + `format` verifier | `math` |
| `configs/grpo_code_mbpp.yaml` | GRPO with sandboxed Python `code` verifier | `mbpp` |

## Documentation

| File | Contents |
|------|----------|
| [CLI Reference](docs/cli_reference.md) | **Todos los comandos, flags, overrides, serving Web UI, `curl`, OpenAI SDK, `torchrun` y `pytest`** |
| [Advanced Methods](docs/advanced_methods.md) | MLA, DeepSeekMoE, Expert Choice, LoopedTransformer, DiffAttn, Mamba-2, Gated DeltaNet, mHC, MTP, Hybrid LLMs |
| [Inference & Serving](docs/inference_serving.md) | KV-Cache, FlashAttention/SDPA, Speculative Decoding, Continuous Batching, Quantization, PEFT, Distributed, API REST, Alignment & Benchmarks |
| [Future Work Status](docs/future_work.md) | All 12 original future work items marked implemented with module & CLI links |
| [Architecture](docs/architecture.md) | Core model, blocks, config system |
| [Attention](docs/attention.md) | Attention mechanisms |
| [FFN](docs/ffn.md) | FFN variants |
| [Position](docs/position.md) | Positional encodings |
| [Training Pipeline](docs/training_pipeline.md) | Pretrain → SFT → RM/DPO/PPO → GRPO |
| [Datasets Catalog](docs/datasets_new.md) | Open-source datasets |
| [Results](docs/results.md) | Sweep & pipeline results |
