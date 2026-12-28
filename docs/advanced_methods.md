# Advanced Architectures & Methods

## 1. Normalization & Positional Encodings

- **Norm Registry** (`transformer_impl/norm.py`): `layernorm`, `rmsnorm` (internal fp32 variance with output dtype preserved for `bf16`/`fp16`).
- **Norm Placement** (`model.norm_placement`): `pre` (default), `post`, `sandwich`.
- **QK-Norm** (`model.attention.qk_norm: true`): applies `RMSNorm` to $Q$ and $K$ per head before attention.
- **RoPE / YaRN / ALiBi** (`transformer_impl/position/`):
  - `rope`: Q/K rotary cache with `position_offset` for KV-cache decoding and `rope_theta` propagation.
  - `yarn`: NTK-by-parts frequency interpolation + `mscale` for context extension (`yarn_scale`, `original_max_len`).
  - `alibi`: geometric per-head linear distance biases with offset support.

## 2. Attention & Sequence Mechanisms

### Multi-Head Latent Attention (`mla`)
`transformer_impl/attention/mla.py` — DeepSeek-V2/V3 style:
- Compresses $K, V$ jointly into a low-rank latent vector $c_t^{KV} = \text{RMSNorm}(W^{DKV} h_t)$ of dimension `kv_lora_rank`.
- Optional query compression via `q_lora_rank`.
- **Decoupled RoPE** (`qk_rope_head_dim`) with shared key $k_t^R$ across heads.
- **Latent KV-Cache**: caches only $(c_t^{KV}, k_t^R)$ during inference.
- **Weight Absorption** (`absorb_weights: true`): scores queries directly against compressed `c_kv` by absorbing $W^{UK}$ and $W^{UV}$.

### Differential Attention (`diff_attn`)
`transformer_impl/attention/diff_attn.py` — Ye et al. (2024):
- Subtracts two softmax attention maps scaled by a depth-dependent reparameterized learnable $\lambda$ to cancel attention noise, followed by per-head `RMSNorm`.

### Mamba-2 / SSD (`mamba2`)
`transformer_impl/attention/mamba2.py` — Dao & Gu (2024):
- Structured State Space Duality with parallel `[z, x, B, C, dt]` projection, scalar per-head decay, chunked intra-block matmul + inter-block recurrence (`chunk_size`), and exact $O(1)$ recurrent step caching (`RecurrentStateCache`).

### Gated DeltaNet (`gated_deltanet`)
`transformer_impl/attention/gated_deltanet.py` — Yang et al. (2024/2025):
- Linear-time associative matrix memory with forget gate $\alpha_t$ and delta update rate $\beta_t$, $L_2$-normalized $q/k$, short causal depthwise convolutions, gated `RMSNorm`, and exact $O(1)$ `RecurrentStateCache` decoding.

## 3. Advanced Mixture-of-Experts (`transformer_impl/ffn/`)

- **`moe`** (`moe.py`): vectorized sorted-token dispatch (`argsort` + `bincount` + `index_add_`), supports `expert_type: standard | swiglu`, `router_z_loss_coef`, `router_jitter`, `capacity_factor`, and `get_routing_stats()`.
- **`deepseek_moe`** (`deepseek_moe.py`): always-active fused **Shared Experts** + fine-grained routed SwiGLU experts stored as 3D batched parameters `(E, D, 2*D_ff)` executed in 2 parallel `torch.bmm` calls (zero Python loop / zero `.tolist()` CPU-GPU sync during training) + **Auxiliary-Loss-Free Load Balancing** (dynamic per-expert `expert_bias` affecting only top-$k$ selection, updated post-step via `update_load_balance_bias()`).
- **`expert_choice_moe`** (`expert_choice_moe.py`): transposed routing where each expert chooses its top-$C$ tokens (zero aux loss, balanced by construction) with automatic token-choice fallback during single-token decode.

MoE routing statistics (`load_cv`, `routing_entropy`, `dropped_fraction`, `aux_loss`, `z_loss`) and Looped stats (`Looped/AvgSteps`, `Looped/PonderLoss`) are logged to TensorBoard by `BaseTrainer`.

### GPU Speedups & AutoBudget Scaling (`transformer_impl/utils/scaling.py`)
- **Mamba-2 SSD in `bf16` Tensor Cores**: keeps decay `A_cumsum`/`exp` in `fp32` while running block matmuls in active `bf16`.
- **Zero-sync causal SDPA**: masks created by `generate_causal_mask()` are tagged `_is_causal_tril` so `sdpa_attention` enters the FlashAttention `is_causal=True` path without `.item()` host syncs.
- **AutoBudget** (`auto_budget: true`, `tokens_per_param` / `target_epochs`): computes total, MoE-active, and loop-equivalent parameters, dataset token count, recommended `max_steps` / `warmup_steps`, emits warnings when `effective_epochs > max_epochs_warning` (data-constrained regime) or undertrained vs Chinchilla (~20 tok/param), and logs `Scaling/*` to TensorBoard.
- **Training knobs**: `fused_adamw: true`, `tf32: true`, `num_workers`, `pin_memory`, `compile_model`, and `dataset.packing: true`.

## 4. Complex Block & Model Topologies (`transformer_impl/blocks/`)

### LoopedTransformer (`architecture: looped`)
`transformer_impl/blocks/looped_block.py`:
- **Prelude → Weight-Tied Recurrent Core → Coda**.
- **Input injection**: `add`, `gated` (learned sigmoid gate), or `none`.
- **Step embedding**: iteration-indexed embedding added before each loop step.
- **Halting modes**:
  - `fixed`: runs exact `num_loops` (override at inference via `model.generate(..., num_loops=K)` for **Test-Time Compute Scaling**).
  - `act`: Adaptive Computation Time with per-token halting + `ponder_cost` auxiliary loss.
  - `ponder`: PonderNet geometric halting distribution with KL prior regularization.
- **Truncated BPTT** (`bptt_steps`) to bound activation memory.

### Manifold-Constrained Hyper-Connections (`residual_type: mhc`)
`transformer_impl/blocks/hyper_connections.py`:
- Expands residual stream to `hc_expansion_rate` parallel streams and mixes them via doubly-stochastic matrices projected onto the Birkhoff polytope using **Sinkhorn-Knopp** iterations (`hc_sinkhorn_iters`).

### Multi-Token Prediction (`mtp_num_heads > 0`)
`transformer_impl/blocks/mtp.py`:
- Sequential MTP modules sharing `token_embedding` and `output_layer`.
- Adds averaged auxiliary CE loss weighted by `mtp_loss_coef` during training (`PreTrainer` / `train.py`).
- Drafts $K$ candidate tokens in inference for native **Speculative Decoding**.

### Heterogeneous Per-Layer LLMs (`model.layer_pattern`)
`transformer_impl/config.py` + `transformer_impl/model.py`:
- Define a list of per-layer overrides (`attention`, `ffn`, `norm_type`, `norm_placement`, `dropout`, etc.) cycled across `num_layers`.
- See [`configs/hybrid_heterogeneous_llm.yaml`](../configs/hybrid_heterogeneous_llm.yaml) for a 6-layer Jamba/DeepSeek/DeltaNet example mixing `mamba2`, `gated_deltanet`, `window`, `diff_attn`, `mla`, `swiglu`, `deepseek_moe`, `expert_choice_moe`, `mhc`, and `mtp_num_heads: 2`.
