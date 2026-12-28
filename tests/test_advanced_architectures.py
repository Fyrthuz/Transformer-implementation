"""Comprehensive tests for Phases 0-3: Norms, SDPA, RoPE/YaRN/ALiBi,
MLA, Differential Attention, Mamba-2 (SSD), Gated DeltaNet,
Vectorized MoE, DeepSeekMoE, Expert Choice MoE, LoopedTransformer, mHC,
Hybrid layer_pattern, MTP, and Gradient Checkpointing.
"""
import math
import torch
import pytest

from transformer_impl.config import config_from_dict, ExperimentConfig
from transformer_impl.model import Transformer
from transformer_impl.norm import get_norm, RMSNorm
from transformer_impl.attention import ATTENTION_REGISTRY, get_attention
from transformer_impl.ffn import FFN_REGISTRY, get_ffn
from transformer_impl.position import POSITION_REGISTRY
from transformer_impl.blocks.hyper_connections import sinkhorn_knopp


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_cfg(**model_overrides):
    base = {
        "name": "test_adv",
        "model": {
            "d_model": 64,
            "num_layers": 2,
            "dropout": 0.0,
            "attention": {"type": "mha", "num_heads": 4, "d_state": 8, "expand_factor": 2, "d_conv": 3, "headdim": 16, "chunk_size": 8},
            "ffn": {"type": "swiglu", "d_ff": 128, "num_experts": 4, "top_k": 2},
            "position": {"type": "rope", "max_len": 256, "rope_theta": 10000.0},
        },
    }
    for k, v in model_overrides.items():
        if isinstance(v, dict) and isinstance(base["model"].get(k), dict):
            base["model"][k].update(v)
        else:
            base["model"][k] = v
    return config_from_dict(base)


def _check_fwd_bwd(model, vocab_size=128, seq_len=24, batch_size=2):
    model = model.to(DEVICE).train()
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=DEVICE)
    mask = model.generate_causal_mask(seq_len, DEVICE)
    logits = model(x, mask=mask)
    assert logits.shape == (batch_size, seq_len, vocab_size)
    assert not torch.isnan(logits).any(), "NaN in logits"
    assert not torch.isinf(logits).any(), "Inf in logits"

    aux = model.auxiliary_losses()
    loss = logits.mean() + (0.01 * sum(aux) if aux else 0.0)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0, "No gradients computed"
    for g in grads:
        assert not torch.isnan(g).any(), "NaN in gradients"


# ---------------------------------------------------------------------------
# Phase 0: Norms, Positional Encodings, SDPA, Gradient Checkpointing
# ---------------------------------------------------------------------------

def test_rmsnorm_fp16_bf16_stability():
    norm = RMSNorm(64).to(DEVICE)
    x = torch.randn(2, 8, 64, device=DEVICE, dtype=torch.bfloat16)
    y = norm(x)
    assert y.dtype == torch.bfloat16
    assert not torch.isnan(y).any()


def test_norm_placements():
    for norm_type in ("layernorm", "rmsnorm"):
        for placement in ("pre", "post", "sandwich"):
            cfg = _make_cfg(norm_type=norm_type, norm_placement=placement, attention={"type": "mha", "qk_norm": True})
            _check_fwd_bwd(Transformer(cfg, 128))


def test_position_encodings_all():
    for pos in sorted(POSITION_REGISTRY.keys()):
        cfg = _make_cfg(position={"type": pos, "max_len": 256, "yarn_scale": 2.0, "original_max_len": 64})
        _check_fwd_bwd(Transformer(cfg, 128))


def test_sdpa_matches_manual_fallback():
    torch.manual_seed(0)
    m_flash = get_attention("mha", d_model=64, num_heads=4, dropout=0.0, use_flash_attention=True).to(DEVICE).eval()
    m_manual = get_attention("mha", d_model=64, num_heads=4, dropout=0.0, use_flash_attention=False).to(DEVICE).eval()
    m_manual.load_state_dict(m_flash.state_dict())

    x = torch.randn(2, 16, 64, device=DEVICE)
    mask = torch.tril(torch.ones(16, 16, device=DEVICE)).unsqueeze(0)
    y1 = m_flash(x, mask=mask)
    y2 = m_manual(x, mask=mask)
    assert torch.allclose(y1, y2, atol=1e-5)


def test_gradient_checkpointing_exact():
    torch.manual_seed(42)
    cfg_no = _make_cfg(gradient_checkpointing=False)
    m_no = Transformer(cfg_no, 128).to(DEVICE).train()
    cfg_gc = _make_cfg(gradient_checkpointing=True)
    m_gc = Transformer(cfg_gc, 128).to(DEVICE).train()
    m_gc.load_state_dict(m_no.state_dict())

    x = torch.randint(0, 128, (2, 16), device=DEVICE)
    mask = m_no.generate_causal_mask(16, DEVICE)
    l1 = m_no(x, mask=mask).mean()
    l2 = m_gc(x, mask=mask).mean()
    assert torch.allclose(l1, l2, atol=1e-5)
    l1.backward()
    l2.backward()
    for p1, p2 in zip(m_no.parameters(), m_gc.parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4)


def test_tie_word_embeddings():
    cfg = _make_cfg(tie_word_embeddings=True)
    m = Transformer(cfg, 128)
    assert m.output_layer.weight is m.embedding.token_embedding.weight
    _check_fwd_bwd(m)


# ---------------------------------------------------------------------------
# Phase 1: MLA, Differential Attention, Mamba-2 (SSD), Gated DeltaNet
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("attn_type", ["mla", "diff_attn", "mamba2", "gated_deltanet"])
def test_new_attention_mechanisms_fwd_bwd(attn_type):
    cfg = _make_cfg(attention={"type": attn_type, "num_heads": 4, "kv_lora_rank": 16, "q_lora_rank": 32, "qk_rope_head_dim": 8})
    _check_fwd_bwd(Transformer(cfg, 128), seq_len=20)


def test_mla_weight_absorption_equivalence():
    torch.manual_seed(7)
    mla = get_attention(
        "mla", d_model=64, num_heads=4, dropout=0.0,
        kv_lora_rank=24, q_lora_rank=32, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
        use_flash_attention=False,
    ).to(DEVICE).eval()
    x = torch.randn(2, 12, 64, device=DEVICE)
    mask = torch.tril(torch.ones(12, 12, device=DEVICE)).unsqueeze(0)
    y_std = mla(x, mask=mask, absorb_override=False)
    y_abs = mla(x, mask=mask, absorb_override=True)
    # Allow TF32 matmul rounding (~5e-4) when TF32 Tensor Cores are enabled
    assert torch.allclose(y_std, y_abs, atol=5e-4), f"Max diff: {(y_std - y_abs).abs().max().item()}"


def test_all_registered_attentions_smoke():
    for attn_name in sorted(ATTENTION_REGISTRY.keys()):
        cfg = _make_cfg(attention={"type": attn_name, "num_heads": 4, "num_kv_heads": 2, "window_size": 8, "dilation": 2})
        _check_fwd_bwd(Transformer(cfg, 64), vocab_size=64, seq_len=16)


# ---------------------------------------------------------------------------
# Phase 2: Advanced MoE (Vectorized MoE, DeepSeekMoE, Expert Choice MoE)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ffn_type", ["moe", "deepseek_moe", "expert_choice_moe"])
def test_advanced_moe_fwd_bwd(ffn_type):
    cfg = _make_cfg(
        ffn={
            "type": ffn_type, "d_ff": 128, "num_experts": 4, "top_k": 2,
            "num_shared_experts": 1, "expert_type": "swiglu", "router_z_loss_coef": 0.01,
            "aux_loss_free": True, "bias_update_speed": 0.01, "capacity_factor": 1.25,
        }
    )
    m = Transformer(cfg, 128)
    _check_fwd_bwd(m, seq_len=16, batch_size=2)
    stats = m.get_moe_stats()
    assert "load_cv" in stats and "routing_entropy" in stats


def test_deepseek_moe_aux_loss_free_bias_updates():
    torch.manual_seed(0)
    moe = get_ffn(
        "deepseek_moe", d_model=32, d_ff=64, num_experts=4, top_k=1,
        num_shared_experts=1, aux_loss_free=True, bias_update_speed=0.1, dropout=0.0,
    ).to(DEVICE).train()
    # Bias starts at zero
    assert torch.allclose(moe.expert_bias, torch.zeros_like(moe.expert_bias))
    # Force router logits to strongly prefer expert 0
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0].fill_(1.0)
    x = torch.ones(2, 8, 32, device=DEVICE)
    _ = moe(x)
    # Auxiliary load-balance loss must be zero in aux-loss-free mode
    assert moe.aux_loss.item() == 0.0
    moe.update_load_balance_bias()
    # Expert 0 was overloaded so its bias should decrease; others should increase
    assert moe.expert_bias[0].item() < 0.0
    assert (moe.expert_bias[1:] > 0.0).all()


def test_expert_choice_single_token_decode_safe():
    moe = get_ffn("expert_choice_moe", d_model=32, d_ff=64, num_experts=8, top_k=2, dropout=0.0).to(DEVICE).eval()
    x = torch.randn(1, 1, 32, device=DEVICE)
    y = moe(x)
    assert y.shape == (1, 1, 32)
    assert not torch.isnan(y).any()


# ---------------------------------------------------------------------------
# Phase 3: LoopedTransformer, mHC, Hybrid layer_pattern, MTP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("halting_type", ["fixed", "act", "ponder"])
def test_looped_transformer_modes(halting_type):
    cfg = _make_cfg(
        architecture="looped",
        norm_type="rmsnorm",
        attention={"type": "gqa", "num_heads": 4, "num_kv_heads": 2},
        looped={
            "prelude_layers": 1, "core_layers": 1, "coda_layers": 1,
            "num_loops": 4, "halting_type": halting_type,
            "input_injection": "gated", "step_embedding": True, "bptt_steps": 2,
            "ponder_cost_coef": 0.05,
        },
    )
    m = Transformer(cfg, 128)
    _check_fwd_bwd(m, seq_len=16)
    if halting_type in ("act", "ponder"):
        assert len(m.auxiliary_losses()) > 0
        assert m.auxiliary_losses()[0].item() >= 0.0


def test_looped_transformer_test_time_compute_scaling():
    cfg = _make_cfg(
        architecture="looped",
        looped={"prelude_layers": 1, "core_layers": 1, "coda_layers": 1, "num_loops": 2, "halting_type": "fixed"},
    )
    m = Transformer(cfg, 128).to(DEVICE).eval()
    x = torch.randint(0, 128, (1, 12), device=DEVICE)
    with torch.no_grad():
        y2 = m(x, num_loops=2)
        y6 = m(x, num_loops=6)
    assert y2.shape == y6.shape == (1, 12, 128)
    assert not torch.allclose(y2, y6)


def test_mhc_sinkhorn_doubly_stochastic():
    log_alpha = torch.randn(2, 8, 4, 4, device=DEVICE)
    M = sinkhorn_knopp(log_alpha, n_iters=20)
    assert torch.allclose(M.sum(dim=-1), torch.ones(2, 8, 4, device=DEVICE), atol=1e-4)
    assert torch.allclose(M.sum(dim=-2), torch.ones(2, 8, 4, device=DEVICE), atol=1e-4)
    assert (M >= 0).all()

    cfg = _make_cfg(residual_type="mhc", hc_expansion_rate=4, hc_sinkhorn_iters=10, norm_type="rmsnorm")
    _check_fwd_bwd(Transformer(cfg, 128), seq_len=16)


def test_hybrid_heterogeneous_layer_pattern():
    cfg = _make_cfg(
        num_layers=4,
        norm_type="rmsnorm",
        residual_type="mhc",
        layer_pattern=[
            {"attention": {"type": "mamba2", "headdim": 16, "chunk_size": 8}, "ffn": {"type": "swiglu", "d_ff": 128}},
            {"attention": {"type": "gated_deltanet", "num_heads": 4}, "ffn": {"type": "deepseek_moe", "num_experts": 4, "top_k": 2}},
            {"attention": {"type": "diff_attn", "num_heads": 4}, "ffn": {"type": "expert_choice_moe", "num_experts": 4, "top_k": 2}},
            {"attention": {"type": "mla", "num_heads": 4, "kv_lora_rank": 16}, "ffn": {"type": "deepseek_moe", "num_experts": 4, "top_k": 2}},
        ],
    )
    m = Transformer(cfg, 128)
    assert m.layers[0].attn_type == "mamba2"
    assert m.layers[1].attn_type == "gated_deltanet"
    assert m.layers[2].attn_type == "diff_attn"
    assert m.layers[3].attn_type == "mla"
    _check_fwd_bwd(m, seq_len=16)


def test_mtp_forward_and_draft():
    cfg = _make_cfg(mtp_num_heads=2, mtp_loss_coef=0.3, attention={"type": "mla", "num_heads": 4, "kv_lora_rank": 16})
    m = Transformer(cfg, 128).to(DEVICE).train()
    tokens = torch.randint(0, 128, (2, 16), device=DEVICE)
    mask = m.generate_causal_mask(15, DEVICE)
    logits, mtp_loss = m.forward_with_mtp(tokens, mask=mask)
    assert logits.shape == (2, 15, 128)
    assert mtp_loss.item() > 0.0
    (logits.mean() + mtp_loss).backward()

    # Inference draft tokens
    m.eval()
    with torch.no_grad():
        h_last = m.forward_hidden(tokens[:, :8])[:, -1:, :]
        first_tok = m.output_layer(h_last).argmax(dim=-1)
        draft_ids, draft_probs = m.mtp_head.predict_draft_tokens(
            h_last, first_tok, m.embedding.token_embedding, m.output_layer, temperature=0.0,
        )
    assert draft_ids.shape == (2, 2)
    assert len(draft_probs) == 2


@pytest.mark.parametrize(
    "cfg_path",
    [
        "configs/mla_deepseek_moe_fineweb.yaml",
        "configs/looped_transformer_tinystories.yaml",
        "configs/hybrid_heterogeneous_llm.yaml",
        "configs/sft_qlora_dolly.yaml",
        "configs/sft_dora_oasst.yaml",
        "configs/rm_ultrafeedback.yaml",
        "configs/ppo_with_rm_hhrlhf.yaml",
        "configs/grpo_math_verifier.yaml",
        "configs/grpo_code_mbpp.yaml",
    ],
)
def test_all_new_yaml_configs_instantiate_and_run(cfg_path):
    from transformer_impl.config import config_from_yaml
    from transformer_impl.peft import apply_peft

    cfg = config_from_yaml(cfg_path)
    cfg.model.d_model = 64
    cfg.model.attention.num_heads = 4
    if cfg.model.attention.num_kv_heads is not None:
        cfg.model.attention.num_kv_heads = min(cfg.model.attention.num_kv_heads, 2)
    cfg.model.ffn.d_ff = 128
    if "hybrid_heterogeneous_llm" not in cfg_path:
        cfg.model.num_layers = 2
    else:
        cfg.model.num_layers = 6
        for entry in cfg.model.layer_pattern:
            if "attention" in entry and "num_heads" in entry["attention"]:
                entry["attention"]["num_heads"] = 4
            if "attention" in entry and "headdim" in entry["attention"]:
                entry["attention"]["headdim"] = 16
            if "attention" in entry and "chunk_size" in entry["attention"]:
                entry["attention"]["chunk_size"] = 8
            if "ffn" in entry and "d_ff" in entry["ffn"]:
                entry["ffn"]["d_ff"] = 128

    model = Transformer(cfg, vocab_size=64).to(DEVICE)
    if cfg.peft.enabled:
        apply_peft(model, cfg.peft)

    model.train()
    x = torch.randint(0, 64, (2, 16), device=DEVICE)
    mask = model.generate_causal_mask(16, DEVICE)
    logits = model(x, mask=mask)
    assert logits.shape == (2, 16, 64)
    assert not torch.isnan(logits).any()
    aux = model.auxiliary_losses()
    loss = logits.mean() + (0.01 * sum(aux) if aux else 0.0)
    loss.backward()
    model.update_moe_biases()

    # Cached autoregressive generation smoke test
    model.eval()
    prompt = torch.randint(0, 64, (1, 6), device=DEVICE)
    gen = model.generate(prompt, max_new_tokens=3, temperature=0.0, device=DEVICE, use_cache=True)
    assert gen.shape == (1, 9)
    assert not torch.isnan(gen.float()).any()
