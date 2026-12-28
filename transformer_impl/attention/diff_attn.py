import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import register_attention
from transformer_impl.norm import RMSNorm


@register_attention("diff_attn")
class DifferentialAttention(nn.Module):
    """Differential Transformer Attention (Ye et al., 2024).

    Computes the difference between two softmax attention maps scaled by a
    reparameterized learnable lambda dependent on layer depth, cancelling
    attention noise, followed by per-head RMSNorm.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        scale_attention: bool = True,
        layer_idx: int = 0,
        **kwargs,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale_attention = scale_attention
        self.layer_idx = layer_idx

        # Two query/key sub-heads per differential head, value has full head_dim
        self.w_q = nn.Linear(d_model, 2 * d_model, bias=False)
        self.w_k = nn.Linear(d_model, 2 * d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        self.lambda_q1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)

        self.subln = RMSNorm(self.head_dim)
        self.scale = (1.0 / math.sqrt(self.head_dim)) if scale_attention else 1.0

    def _compute_lambda(self) -> torch.Tensor:
        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float())
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float())
        return lambda_1 - lambda_2 + self.lambda_init

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_key_value=None,
        use_cache: bool = False,
        position_offset: int = 0,
        rotary_emb=None,
        alibi_bias: torch.Tensor | None = None,
    ):
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if rotary_emb is not None:
            q = rotary_emb.apply_rotary(q, position_offset=position_offset)
            k = rotary_emb.apply_rotary(k, position_offset=position_offset)

        new_cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import StandardKVCache
            cache = past_key_value if past_key_value is not None else StandardKVCache()
            k, v = cache.update(k, v)
            new_cache = cache

        q1, q2 = q.chunk(2, dim=1)  # each (B, H, T_q, D)
        k1, k2 = k.chunk(2, dim=1)  # each (B, H, T_k, D)

        scores1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale
        scores2 = torch.matmul(q2, k2.transpose(-2, -1)) * self.scale

        if alibi_bias is not None:
            ab = alibi_bias.to(device=scores1.device, dtype=scores1.dtype)
            scores1 = scores1 + ab
            scores2 = scores2 + ab

        if mask is not None:
            m = mask
            if m.dim() == 2:
                m = m.unsqueeze(0).unsqueeze(0)
            elif m.dim() == 3:
                m = m.unsqueeze(1)
            scores1 = scores1.masked_fill(m == 0, float("-inf"))
            scores2 = scores2.masked_fill(m == 0, float("-inf"))

        attn1 = F.softmax(scores1, dim=-1)
        attn2 = F.softmax(scores2, dim=-1)

        lambda_full = self._compute_lambda().to(attn1.dtype)
        attn = attn1 - lambda_full * attn2
        if self.training and self.dropout.p > 0:
            attn = F.dropout(attn, p=self.dropout.p, training=True)

        context = torch.matmul(attn, v)  # (B, H, T_q, D)
        context = self.subln(context) * (1.0 - self.lambda_init)
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.w_o(context)
        if use_cache:
            return out, new_cache
        return out
