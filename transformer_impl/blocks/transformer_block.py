import torch
import torch.nn as nn
from transformer_impl.attention import get_attention
from transformer_impl.ffn import get_ffn
from transformer_impl.norm import get_norm
from transformer_impl.config import ModelConfig
from .hyper_connections import ManifoldHyperConnection


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int = 0, num_layers: int = 1):
        super().__init__()
        self.layer_idx = layer_idx
        self.norm_placement = getattr(config, "norm_placement", "pre")
        self.residual_type = getattr(config, "residual_type", "standard")
        self.pos_type = config.position.type
        self.apply_pos_to_qk = getattr(config.position, "apply_to_qk", True)

        attn_drop = config.attention_dropout if config.attention_dropout is not None else config.dropout
        ffn_drop = config.ffn_dropout if config.ffn_dropout is not None else config.dropout

        cfg = config.attention
        attn_kwargs = {
            "d_model": config.d_model,
            "num_heads": cfg.num_heads,
            "dropout": attn_drop,
            "scale_attention": cfg.scale_attention,
            "use_flash_attention": getattr(cfg, "use_flash_attention", True),
            "qk_norm": getattr(cfg, "qk_norm", False),
            "layer_idx": layer_idx,
            "max_len": config.position.max_len,
            "rope_theta": config.position.rope_theta,
            # MLA params
            "kv_lora_rank": getattr(cfg, "kv_lora_rank", 64),
            "q_lora_rank": getattr(cfg, "q_lora_rank", None),
            "qk_nope_head_dim": getattr(cfg, "qk_nope_head_dim", None),
            "qk_rope_head_dim": getattr(cfg, "qk_rope_head_dim", 32),
            "v_head_dim": getattr(cfg, "v_head_dim", None),
            "absorb_weights": getattr(cfg, "absorb_weights", False),
            # Mamba-2 / Gated DeltaNet params
            "headdim": getattr(cfg, "headdim", 32),
            "chunk_size": getattr(cfg, "chunk_size", 64),
            "ngroups": getattr(cfg, "ngroups", 1),
            "num_v_heads": getattr(cfg, "num_v_heads", None),
        }
        if cfg.num_kv_heads is not None:
            attn_kwargs["num_kv_heads"] = cfg.num_kv_heads
        if cfg.window_size is not None:
            attn_kwargs["window_size"] = cfg.window_size
        if cfg.dilation is not None:
            attn_kwargs["dilation"] = cfg.dilation
        if cfg.d_state is not None:
            attn_kwargs["d_state"] = cfg.d_state
        if cfg.expand_factor is not None:
            attn_kwargs["expand_factor"] = cfg.expand_factor
        if cfg.d_conv is not None:
            attn_kwargs["d_conv"] = cfg.d_conv

        self.attention = get_attention(cfg.type, **attn_kwargs)
        self.attn_type = cfg.type

        ffn_cfg = config.ffn
        ffn_kwargs = {
            "d_model": config.d_model,
            "d_ff": ffn_cfg.d_ff,
            "dropout": ffn_drop,
        }
        if ffn_cfg.type in ("moe", "deepseek_moe", "expert_choice_moe"):
            ffn_kwargs.update({
                "num_experts": ffn_cfg.num_experts,
                "top_k": ffn_cfg.top_k,
                "expert_type": getattr(ffn_cfg, "expert_type", "swiglu"),
                "num_shared_experts": getattr(ffn_cfg, "num_shared_experts", 1),
                "expert_d_ff": getattr(ffn_cfg, "expert_d_ff", None),
                "router_z_loss_coef": getattr(ffn_cfg, "router_z_loss_coef", 0.001),
                "aux_loss_free": getattr(ffn_cfg, "aux_loss_free", True),
                "bias_update_speed": getattr(ffn_cfg, "bias_update_speed", 0.001),
                "capacity_factor": getattr(ffn_cfg, "capacity_factor", None),
                "router_jitter": getattr(ffn_cfg, "router_jitter", 0.0),
            })
        elif ffn_cfg.type == "standard":
            ffn_kwargs["activation"] = ffn_cfg.activation
        self.ffn = get_ffn(ffn_cfg.type, **ffn_kwargs)

        norm_type = getattr(config, "norm_type", "layernorm")
        self.norm1 = get_norm(norm_type, config.d_model)
        self.norm2 = get_norm(norm_type, config.d_model)
        if self.norm_placement == "sandwich":
            self.norm1_post = get_norm(norm_type, config.d_model)
            self.norm2_post = get_norm(norm_type, config.d_model)
        else:
            self.norm1_post = None
            self.norm2_post = None

        if self.residual_type == "mhc":
            rate = getattr(config, "hc_expansion_rate", 4)
            iters = getattr(config, "hc_sinkhorn_iters", 10)
            self.mhc_attn = ManifoldHyperConnection(config.d_model, rate, iters, layer_idx=layer_idx)
            self.mhc_ffn = ManifoldHyperConnection(config.d_model, rate, iters, layer_idx=layer_idx)
        else:
            self.mhc_attn = None
            self.mhc_ffn = None

        self.stochastic_depth = config.stochastic_depth > 0.0
        if self.stochastic_depth:
            end = config.stochastic_depth
            start = end / 2.0
            self.drop_prob = start + (end - start) * layer_idx / max(num_layers - 1, 1)
            self.keep_prob = 1.0 - self.drop_prob

    def _call_attention(
        self,
        h: torch.Tensor,
        mask=None,
        past_key_value=None,
        use_cache=False,
        position_offset=0,
        rotary_emb=None,
        alibi_bias=None,
    ):
        try:
            return self.attention(
                h,
                mask=mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
                position_offset=position_offset,
                rotary_emb=rotary_emb,
                alibi_bias=alibi_bias,
            )
        except TypeError:
            # Backward compatibility for any custom registered attention with signature (x, mask=None)
            out = self.attention(h, mask)
            return (out, None) if use_cache else out

    def forward(
        self,
        x: torch.Tensor,
        mask=None,
        past_key_value=None,
        use_cache: bool = False,
        position_offset: int = 0,
        rotary_emb=None,
        alibi_bias=None,
    ):
        if self.residual_type == "mhc" and x.dim() == 4:
            # x is (B, T, n, D)
            attn_in, h_res1, h_post1 = self.mhc_attn.width_connection(x)
            attn_in_n = self.norm1(attn_in) if self.norm_placement in ("pre", "sandwich") else attn_in
            res = self._call_attention(
                attn_in_n, mask=mask, past_key_value=past_key_value, use_cache=use_cache,
                position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
            )
            attn_out, new_cache = res if use_cache else (res, None)
            if self.norm1_post is not None:
                attn_out = self.norm1_post(attn_out)
            x = self.mhc_attn.depth_connection(x, attn_out, h_res1, h_post1)

            ffn_in, h_res2, h_post2 = self.mhc_ffn.width_connection(x)
            ffn_in_n = self.norm2(ffn_in) if self.norm_placement in ("pre", "sandwich") else ffn_in
            ffn_out = self.ffn(ffn_in_n)
            if self.norm2_post is not None:
                ffn_out = self.norm2_post(ffn_out)
            x = self.mhc_ffn.depth_connection(x, ffn_out, h_res2, h_post2)
            return (x, new_cache) if use_cache else x

        # Standard residual path
        if self.stochastic_depth and self.training and not use_cache:
            if torch.rand(1).item() < self.drop_prob:
                return x
            scale = 1.0 / self.keep_prob
        else:
            scale = 1.0

        if self.norm_placement == "post":
            res = self._call_attention(
                x, mask=mask, past_key_value=past_key_value, use_cache=use_cache,
                position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
            )
            attn_out, new_cache = res if use_cache else (res, None)
            x = self.norm1(x + attn_out * scale)
            x = self.norm2(x + self.ffn(x) * scale)
        elif self.norm_placement == "sandwich":
            res = self._call_attention(
                self.norm1(x), mask=mask, past_key_value=past_key_value, use_cache=use_cache,
                position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
            )
            attn_out, new_cache = res if use_cache else (res, None)
            x = x + self.norm1_post(attn_out) * scale
            x = x + self.norm2_post(self.ffn(self.norm2(x))) * scale
        else:  # pre-norm (default)
            res = self._call_attention(
                self.norm1(x), mask=mask, past_key_value=past_key_value, use_cache=use_cache,
                position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
            )
            attn_out, new_cache = res if use_cache else (res, None)
            x = x + attn_out * scale
            x = x + self.ffn(self.norm2(x)) * scale

        if use_cache:
            return x, new_cache
        return x

    def auxiliary_losses(self):
        if hasattr(self.ffn, "auxiliary_losses"):
            return self.ffn.auxiliary_losses()
        return []

    def update_moe_biases(self):
        if hasattr(self.ffn, "update_load_balance_bias"):
            self.ffn.update_load_balance_bias()

    def get_moe_stats(self) -> dict[str, float] | None:
        if hasattr(self.ffn, "get_routing_stats"):
            return self.ffn.get_routing_stats()
        return None
