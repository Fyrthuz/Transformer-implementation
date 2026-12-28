import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import register_attention
from .sdpa import sdpa_attention
from transformer_impl.norm import RMSNorm
from transformer_impl.position.rope import RotaryEmbeddingCache


@register_attention("mla")
class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V2/V3 Multi-Head Latent Attention (MLA).

    Compresses K/V jointly into a low-rank latent vector c_kv of dimension
    kv_lora_rank, pairs non-positional Q/K with decoupled RoPE projections
    (with k_pe shared across all heads), and caches only (c_kv, k_pe) during
    inference. Optionally supports weight absorption (absorb_weights=True)
    to score queries directly in the compressed latent space.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        scale_attention: bool = True,
        use_flash_attention: bool = True,
        kv_lora_rank: int = 64,
        q_lora_rank: int | None = None,
        qk_nope_head_dim: int | None = None,
        qk_rope_head_dim: int = 32,
        v_head_dim: int | None = None,
        absorb_weights: bool = False,
        max_len: int = 5000,
        rope_theta: float = 10000.0,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.scale_attention = scale_attention
        self.use_flash_attention = use_flash_attention
        self.absorb_weights = absorb_weights
        self.dropout = nn.Dropout(dropout)

        head_dim = max(4, d_model // num_heads)
        # Ensure decoupled rope dim is even and fits comfortably even for small test models (e.g. d_model=64, h=4)
        rope_dim = min(qk_rope_head_dim, head_dim)
        rope_dim = max(2, rope_dim - (rope_dim % 2))
        if qk_nope_head_dim is None:
            nope_dim = max(2, head_dim - rope_dim)
        else:
            nope_dim = qk_nope_head_dim

        self.qk_rope_head_dim = rope_dim
        self.qk_nope_head_dim = nope_dim
        self.qk_head_dim = nope_dim + rope_dim
        self.v_head_dim = v_head_dim if v_head_dim is not None else head_dim
        self.kv_lora_rank = max(4, min(kv_lora_rank, d_model))
        self.q_lora_rank = min(q_lora_rank, d_model) if q_lora_rank is not None else None

        # Query projection (optional low-rank compression)
        if self.q_lora_rank is not None:
            self.w_dq = nn.Linear(d_model, self.q_lora_rank, bias=False)
            self.q_norm = RMSNorm(self.q_lora_rank)
            self.w_uq = nn.Linear(self.q_lora_rank, num_heads * self.qk_nope_head_dim, bias=False)
            self.w_qr = nn.Linear(self.q_lora_rank, num_heads * self.qk_rope_head_dim, bias=False)
        else:
            self.w_dq = None
            self.q_norm = None
            self.w_uq = nn.Linear(d_model, num_heads * self.qk_nope_head_dim, bias=False)
            self.w_qr = nn.Linear(d_model, num_heads * self.qk_rope_head_dim, bias=False)

        # Joint KV latent compression + up-projections
        self.w_dkv = nn.Linear(d_model, self.kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        self.w_uk = nn.Linear(self.kv_lora_rank, num_heads * self.qk_nope_head_dim, bias=False)
        self.w_uv = nn.Linear(self.kv_lora_rank, num_heads * self.v_head_dim, bias=False)

        # Shared decoupled RoPE key projection
        self.w_kr = nn.Linear(d_model, self.qk_rope_head_dim, bias=False)

        # Output projection
        self.w_o = nn.Linear(num_heads * self.v_head_dim, d_model, bias=False)

        # Internal RoPE cache dedicated to decoupled rope dims
        self.rope_cache = RotaryEmbeddingCache(self.qk_rope_head_dim, max_len=max_len, theta=rope_theta)
        self.scale = (1.0 / math.sqrt(self.qk_head_dim)) if scale_attention else 1.0

    def _project_q(self, x: torch.Tensor, position_offset: int, rotary_emb=None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if self.w_dq is not None:
            q_latent = self.q_norm(self.w_dq(x))
            q_nope = self.w_uq(q_latent)
            q_pe = self.w_qr(q_latent)
        else:
            q_nope = self.w_uq(x)
            q_pe = self.w_qr(x)

        q_nope = q_nope.view(B, T, self.num_heads, self.qk_nope_head_dim).transpose(1, 2)
        q_pe = q_pe.view(B, T, self.num_heads, self.qk_rope_head_dim).transpose(1, 2)

        rope = self.rope_cache if (rotary_emb is None or rotary_emb.dim != self.qk_rope_head_dim) else rotary_emb
        q_pe = rope.apply_rotary(q_pe, position_offset=position_offset)
        return q_nope, q_pe

    def _forward_absorbed(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        mask: torch.Tensor | None = None,
        alibi_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute MLA attention directly in compressed latent space by absorbing W_uk and W_uv."""
        B, H, T_q, _ = q_nope.shape
        # w_uk.weight: (H * nope, kv_lora_rank) -> (H, nope, kv_lora_rank)
        w_uk = self.w_uk.weight.view(H, self.qk_nope_head_dim, self.kv_lora_rank)
        w_uv = self.w_uv.weight.view(H, self.v_head_dim, self.kv_lora_rank)

        # Absorb W_uk^T into q_nope: (B, H, T_q, kv_lora_rank)
        q_absorbed = torch.einsum("bhtn,hnc->bhtc", q_nope, w_uk)

        # Content score in latent space + decoupled RoPE score
        scores_nope = torch.matmul(q_absorbed, c_kv.unsqueeze(1).transpose(-2, -1))
        scores_pe = torch.matmul(q_pe, k_pe.transpose(-2, -1))
        scores = (scores_nope + scores_pe) * self.scale

        if alibi_bias is not None:
            scores = scores + alibi_bias.to(device=scores.device, dtype=scores.dtype)
        if mask is not None:
            m = mask
            if m.dim() == 2:
                m = m.unsqueeze(0).unsqueeze(0)
            elif m.dim() == 3:
                m = m.unsqueeze(1)
            scores = scores.masked_fill(m == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        if self.training and self.dropout.p > 0:
            attn = F.dropout(attn, p=self.dropout.p, training=True)

        # Weighted latent sum: (B, H, T_q, kv_lora_rank)
        latent_out = torch.matmul(attn, c_kv.unsqueeze(1))
        # Apply W_uv per head: (B, H, T_q, v_head_dim)
        context = torch.einsum("bhtc,hvc->bhtv", latent_out, w_uv)
        return context

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_key_value=None,
        use_cache: bool = False,
        position_offset: int = 0,
        rotary_emb=None,
        alibi_bias: torch.Tensor | None = None,
        absorb_override: bool | None = None,
    ):
        B, T, _ = x.shape
        q_nope, q_pe = self._project_q(x, position_offset=position_offset, rotary_emb=rotary_emb)

        # Joint KV latent + shared RoPE key
        c_kv = self.kv_norm(self.w_dkv(x))  # (B, T, kv_lora_rank)
        k_pe = self.w_kr(x).view(B, T, 1, self.qk_rope_head_dim).transpose(1, 2)  # (B, 1, T, rope_dim)
        rope = self.rope_cache if (rotary_emb is None or rotary_emb.dim != self.qk_rope_head_dim) else rotary_emb
        k_pe = rope.apply_rotary(k_pe, position_offset=position_offset)

        new_cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import LatentKVCache
            cache = past_key_value if past_key_value is not None else LatentKVCache()
            c_kv, k_pe = cache.update(c_kv, k_pe)
            new_cache = cache

        use_absorb = self.absorb_weights if absorb_override is None else absorb_override
        if use_absorb:
            context = self._forward_absorbed(q_nope, q_pe, c_kv, k_pe, mask=mask, alibi_bias=alibi_bias)
        else:
            T_k = c_kv.size(1)
            k_nope = self.w_uk(c_kv).view(B, T_k, self.num_heads, self.qk_nope_head_dim).transpose(1, 2)
            v = self.w_uv(c_kv).view(B, T_k, self.num_heads, self.v_head_dim).transpose(1, 2)
            k_pe_exp = k_pe.expand(B, self.num_heads, T_k, self.qk_rope_head_dim)

            q = torch.cat([q_nope, q_pe], dim=-1)
            k = torch.cat([k_nope, k_pe_exp], dim=-1)

            context = sdpa_attention(
                q, k, v,
                mask=mask,
                dropout_p=self.dropout.p,
                training=self.training,
                scale=self.scale,
                use_flash=self.use_flash_attention,
                attn_bias=alibi_bias,
            )

        context = context.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.v_head_dim)
        out = self.w_o(context)
        if use_cache:
            return out, new_cache
        return out
