import math
import torch
from . import register_attention
from .sdpa import sdpa_attention
from transformer_impl.norm import RMSNorm


@register_attention("gqa")
class GroupedQueryAttention(torch.nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        num_kv_heads=None,
        dropout=0.1,
        scale_attention=True,
        use_flash_attention=True,
        qk_norm=False,
        **kwargs,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else max(1, num_heads // 4)
        assert num_heads % self.num_kv_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_model = d_model
        self.scale_attention = scale_attention
        self.use_flash_attention = use_flash_attention
        self.qk_norm = qk_norm
        self.w_q = torch.nn.Linear(d_model, num_heads * self.d_k, bias=False)
        self.w_k = torch.nn.Linear(d_model, self.num_kv_heads * self.d_k, bias=False)
        self.w_v = torch.nn.Linear(d_model, self.num_kv_heads * self.d_k, bias=False)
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
        k = self.w_k(x).view(B, T, self.num_kv_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.num_kv_heads, self.d_k).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rotary_emb is not None:
            q = rotary_emb.apply_rotary(q, position_offset=position_offset)
            k = rotary_emb.apply_rotary(k, position_offset=position_offset)

        new_cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import StandardKVCache
            cache = past_key_value if past_key_value is not None else StandardKVCache()
            k, v = cache.update(k, v)
            new_cache = cache

        T_k = k.size(2)
        n_repeat = self.num_heads // self.num_kv_heads
        if n_repeat > 1:
            k_exp = k[:, :, None, :, :].expand(B, self.num_kv_heads, n_repeat, T_k, self.d_k).reshape(B, self.num_heads, T_k, self.d_k)
            v_exp = v[:, :, None, :, :].expand(B, self.num_kv_heads, n_repeat, T_k, self.d_k).reshape(B, self.num_heads, T_k, self.d_k)
        else:
            k_exp, v_exp = k, v

        scale = (1.0 / math.sqrt(self.d_k)) if self.scale_attention else 1.0
        context = sdpa_attention(
            q, k_exp, v_exp,
            mask=mask,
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
