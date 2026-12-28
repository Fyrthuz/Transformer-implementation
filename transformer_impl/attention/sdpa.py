import math
import torch
import torch.nn.functional as F


def _normalize_mask(mask: torch.Tensor | None, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor | None:
    """Normalize arbitrary mask shapes to (B_or_1, 1, T_q, T_k) boolean (True = attend)."""
    if mask is None:
        return None
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError(f"Unsupported mask dim: {mask.dim()}")
    if mask.dtype != torch.bool:
        mask = mask != 0
    return mask.to(device=q.device)


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    scale: float | None = None,
    use_flash: bool = True,
    attn_bias: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Unified scaled dot-product attention with FlashAttention/SDPA fast path.

    Args:
        q: (B, H, T_q, D_k)
        k: (B, H, T_k, D_k)
        v: (B, H, T_k, D_v)
        mask: optional binary/bool mask where 1/True = attend, 0/False = mask out
        dropout_p: dropout probability during training
        training: whether module is in training mode
        scale: optional attention scale factor (defaults to 1/sqrt(D_k))
        use_flash: use torch.nn.functional.scaled_dot_product_attention when available
        attn_bias: optional additive float bias (e.g. ALiBi), broadcastable to (B, H, T_q, T_k)
        is_causal: explicit causal flag when mask is None
    """
    dp = dropout_p if training else 0.0
    if scale is None:
        scale = 1.0 / math.sqrt(q.size(-1))

    if use_flash and hasattr(F, "scaled_dot_product_attention"):
        bool_mask = _normalize_mask(mask, q, k)
        if attn_bias is not None:
            bias = attn_bias.to(device=q.device, dtype=q.dtype)
            if bool_mask is not None:
                neg_inf = torch.finfo(q.dtype).min
                additive = torch.zeros_like(bias) if bias.shape[-2:] == bool_mask.shape[-2:] and bias.size(1) == q.size(1) else torch.zeros(
                    (max(bool_mask.size(0), bias.size(0)), bias.size(1), bool_mask.size(2), bool_mask.size(3)),
                    device=q.device, dtype=q.dtype,
                )
                additive = additive.masked_fill(~bool_mask, neg_inf) + bias
                return F.scaled_dot_product_attention(q, k, v, attn_mask=additive, dropout_p=dp, scale=scale)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dp, scale=scale)

        if bool_mask is None:
            use_causal = is_causal and q.size(2) == k.size(2) and q.size(2) > 1
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp, is_causal=use_causal, scale=scale)

        # Zero-sync fast-path for standard causal masks tagged by generate_causal_mask()
        T_q, T_k = q.size(2), k.size(2)
        if getattr(mask, "_is_causal_tril", False) and T_q == T_k and T_q > 1:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp, is_causal=True, scale=scale)

        # For bool_mask, ensure no row is completely masked to prevent NaNs
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask, dropout_p=dp, scale=scale)

    # Manual fallback
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if attn_bias is not None:
        scores = scores + attn_bias.to(device=scores.device, dtype=scores.dtype)
    if mask is not None:
        bool_mask = _normalize_mask(mask, q, k)
        scores = scores.masked_fill(~bool_mask, float('-inf'))
    elif is_causal and q.size(2) == k.size(2) and q.size(2) > 1:
        causal = torch.tril(torch.ones(q.size(2), k.size(2), device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal[None, None, :, :], float('-inf'))

    attn = F.softmax(scores, dim=-1)
    if dp > 0.0:
        attn = F.dropout(attn, p=dp, training=True)
    return torch.matmul(attn, v)
