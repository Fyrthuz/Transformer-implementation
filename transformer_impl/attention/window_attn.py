import math
import torch
from . import register_attention
from .sdpa import sdpa_attention
from transformer_impl.norm import RMSNorm


@register_attention("window")
class WindowAttention(torch.nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        window_size=64,
        dropout=0.1,
        scale_attention=True,
        use_flash_attention=True,
        qk_norm=False,
        **kwargs,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.window_size = window_size if window_size is not None else 64
        self.scale_attention = scale_attention
        self.use_flash_attention = use_flash_attention
        self.qk_norm = qk_norm
        self.w_q = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_k = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_v = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_o = torch.nn.Linear(d_model, d_model, bias=False)
        self.dropout = torch.nn.Dropout(dropout)
        if qk_norm:
            self.q_norm = RMSNorm(self.d_k)
            self.k_norm = RMSNorm(self.d_k)

    def forward(
        self,
        x,
        mask=None,
        past_key_value=None,
        use_cache=False,
        position_offset=0,
        rotary_emb=None,
        alibi_bias=None,
    ):
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rotary_emb is not None:
            q = rotary_emb.apply_rotary(q, position_offset=position_offset)
            k = rotary_emb.apply_rotary(k, position_offset=position_offset)

        new_cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import SlidingWindowKVCache
            cache = past_key_value if past_key_value is not None else SlidingWindowKVCache(self.window_size)
            k, v = cache.update(k, v)
            new_cache = cache

        T_k = k.size(2)
        if T == 1 and past_key_value is not None:
            # All tokens currently in SlidingWindowKVCache are within the window of the current query
            combined_mask = None
        else:
            half_w = self.window_size // 2
            q_idx = torch.arange(position_offset, position_offset + T, device=x.device).unsqueeze(1)
            k_start = max(0, position_offset + T - T_k)
            k_idx = torch.arange(k_start, k_start + T_k, device=x.device).unsqueeze(0)
            window_attend = (q_idx - k_idx).abs() <= half_w
            # Causal window fallback if mask is provided: ensure every row attends to at least itself
            if mask is not None:
                m = mask
                if m.dim() == 2:
                    m = m.unsqueeze(0).unsqueeze(0)
                elif m.dim() == 3:
                    m = m.unsqueeze(1)
                if m.size(-1) != T_k:
                    m = m[..., -T_k:]
                combined_mask = window_attend[None, None, :, :] & (m != 0).to(x.device)
            else:
                combined_mask = window_attend[None, None, :, :]

        scale = (1.0 / math.sqrt(self.d_k)) if self.scale_attention else 1.0
        context = sdpa_attention(
            q, k, v,
            mask=combined_mask,
            dropout_p=self.dropout.p,
            training=self.training,
            scale=scale,
            use_flash=self.use_flash_attention,
            attn_bias=alibi_bias,
        )
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.w_o(context)
        if use_cache:
            return out, new_cache
        return out
