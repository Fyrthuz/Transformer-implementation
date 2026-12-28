import torch
from . import register_position


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, T, D) or (B, T, D).

    cos/sin are broadcastable to x's shape (e.g. (1, 1, T, D) or (1, T, D)).
    """
    orig_dtype = x.dtype
    cos = cos.to(device=x.device, dtype=orig_dtype)
    sin = sin.to(device=x.device, dtype=orig_dtype)
    d = x.size(-1)
    if d % 2 != 0:
        # Rotate even prefix and leave trailing dim untouched
        x_rot, x_pass = x[..., :-1], x[..., -1:]
        cos = cos[..., : d - 1]
        sin = sin[..., : d - 1]
        out = (x_rot * cos) + (rotate_half(x_rot) * sin)
        return torch.cat((out, x_pass), dim=-1)
    return (x * cos[..., :d]) + (rotate_half(x) * sin[..., :d])


class RotaryEmbeddingCache(torch.nn.Module):
    """Per-head RoPE cos/sin cache with position_offset support for KV-cache decoding."""

    def __init__(self, dim: int, max_len: int = 5000, theta: float = 10000.0):
        super().__init__()
        self.dim = dim - (dim % 2)
        self.max_len = max_len
        self.theta = theta
        self.mscale = 1.0
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None

    def _build_cache(self, seq_len: int, device: torch.device):
        target_len = max(seq_len, self.max_len)
        t = torch.arange(target_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cached = emb.cos() * self.mscale
        self._sin_cached = emb.sin() * self.mscale

    def get_cos_sin(self, seq_len: int, device: torch.device, position_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = position_offset + seq_len
        if self._cos_cached is None or self._cos_cached.size(0) < end_pos or self._cos_cached.device != device:
            self._build_cache(end_pos, device)
        cos = self._cos_cached[position_offset:end_pos].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
        sin = self._sin_cached[position_offset:end_pos].unsqueeze(0).unsqueeze(0)
        return cos, sin

    def apply_rotary(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        seq_len = x.size(-2)
        cos, sin = self.get_cos_sin(seq_len, x.device, position_offset=position_offset)
        if x.dim() == 3:
            cos = cos.squeeze(1)
            sin = sin.squeeze(1)
        return apply_rotary_pos_emb(x, cos, sin)

    def apply(self, fn):
        return super().apply(fn)


@register_position("rope")
class RotaryEmbedding(torch.nn.Module):
    """Embedding-level RoPE wrapper (kept for backward compatibility and non-Q/K blocks)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000, rope_theta: float = 10000.0, **kwargs):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=dropout)
        self.d_model = d_model
        self.max_len = max_len
        self.rope_theta = rope_theta
        self.cache = RotaryEmbeddingCache(d_model, max_len=max_len, theta=rope_theta)

    def forward(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        return self.dropout(self.cache.apply_rotary(x, position_offset=position_offset))
