# Future Work — Estado de Implementación

Todos los elementos listados originalmente como *Future Work* han sido implementados en la versión `0.3.0`, junto con arquitecturas SOTA adicionales (MLA, DeepSeekMoE, Expert Choice MoE, LoopedTransformer, Differential Attention, Mamba-2 SSD, Gated DeltaNet, mHC, MTP y modelos híbridos heterogéneos).

| Funcionalidad | Estado | Módulo / CLI |
|--------------|--------|--------------|
| **KV-cache para inferencia** | Implementado | `transformer_impl/inference/kv_cache.py` (`StandardKVCache`, `LatentKVCache`, `SlidingWindowKVCache`, `RecurrentStateCache`, `ModelCache`), `model.generate(use_cache=True)` |
| **FlashAttention** | Implementado | `transformer_impl/attention/sdpa.py` vía `F.scaled_dot_product_attention` (FlashAttention-2 / cuDNN en CUDA, fallback manual) |
| **FSDP / Distributed Data Parallel** | Implementado | `transformer_impl/distributed/ddp_fsdp.py` (auto-detección `torchrun`, `DistributedSampler`, auto-wrap por `TransformerBlock`) |
| **Tensor Parallelism / Pipeline Parallelism** | Implementado | `transformer_impl/distributed/tensor_parallel.py` (`ColumnParallelLinear`, `RowParallelLinear`, `parallelize_model_tp`) y `pipeline_parallel.py` (`GPipe`, `1F1B`) |
| **LoRA / QLoRA / DoRA (PEFT)** | Implementado | `transformer_impl/peft/` (`LoRALinear`, `DoRALinear`, `QLoRALinear` NF4 puro en PyTorch), `peft:` en YAML |
| **Gradient Checkpointing** | Implementado | `model.gradient_checkpointing: true` en `transformer_impl/model.py` (`use_reentrant=False`) |
| **Serving / API REST** | Implementado | `transformer_impl/serving/server.py` (FastAPI OpenAI-compatible + SSE streaming), `python run.py serve` |
| **Evaluación benchmarks (MMLU, HellaSwag, ARC, PIQA, GSM8K, MBPP)** | Implementado | `transformer_impl/eval/` (`BenchmarkEvaluator`, `TransformerLMEvalWrapper` para `lm-eval`), `python run.py benchmark` |
| **Continuous batching** | Implementado | `transformer_impl/inference/engine.py` (`InferenceEngine`, iteration-level scheduling) |
| **Quantization (RTN INT8/INT4, AWQ, GPTQ)** | Implementado | `transformer_impl/quantization/` (`QuantizedLinear`, RTN, AWQ, GPTQ), `python run.py quantize` |
| **Verificador externo para GRPO** | Implementado | `transformer_impl/verifiers/` (`MathVerifier`, `CodeVerifier` sandboxed, `FormatVerifier`, `CompositeVerifier`) |
| **Reward model entrenado para PPO** | Implementado | `transformer_impl/reward_model.py`, `losses/rm_loss.py`, `trainers/reward_model.py`, `python run.py train_rm` + `ppo.reward_model_path` |

## Documentación Relacionada

- [Arquitecturas Avanzadas](advanced_methods.md): MLA, DeepSeekMoE, Expert Choice, LoopedTransformer, DiffAttn, Mamba-2, Gated DeltaNet, mHC, MTP, capas híbridas.
- [Inferencia, PEFT, Cuantización, Serving y Distribuido](inference_serving.md): KV-Cache, Speculative Decoding, Continuous Batching, Quantization, PEFT, DDP/FSDP/TP/PP, API REST y Benchmarks.
