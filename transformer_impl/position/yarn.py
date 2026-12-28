import math
import torch
from . import register_position
from .rope import RotaryEmbeddingCache


def _yarn_find_correction_dim(num_rotations: float, dim: int, base: float = 10000.0, max_position_embeddings: int = 2048) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def _yarn_find_correction_range(low_rot: float, high_rot: float, dim: int, base: float = 10000.0, max_position_embeddings: int = 2048) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low: float, high: float, dim: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if low == high:
        high += 0.001
    linear_func = (torch.arange(dim, dtype=dtype) - low) / (high - low)
    return torch.clamp(linear_func, 0.0, 1.0)


class YaRNRotaryCache(RotaryEmbeddingCache):
    """YaRN (Yet another RoPE extensioN) cache using NTK-by-parts interpolation + mscale."""

    def __init__(
        self,
        dim: int,
        max_len: int = 8192,
        theta: float = 10000.0,
        yarn_scale: float = 2.0,
        original_max_len: int = 512,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ):
        torch.nn.Module.__init__(self)
        self.dim = dim - (dim % 2)
        self.max_len = max_len
        self.theta = theta
        self.yarn_scale = max(float(yarn_scale), 1.0)
        self.original_max_len = original_max_len
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow

        pos_freqs = theta ** (torch.arange(0, self.dim, 2).float() / self.dim)
        inv_freq_extrapolation = 1.0 / pos_freqs
        inv_freq_interpolation = 1.0 / (self.yarn_scale * pos_freqs)

        low, high = _yarn_find_correction_range(beta_fast, beta_slow, self.dim, theta, original_max_len)
        ramp = _yarn_linear_ramp_mask(low, high, self.dim // 2, dtype=torch.float32)
        inv_freq_mask = 1.0 - ramp
        inv_freq = inv_freq_interpolation * (1.0 - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mscale = 0.1 * math.log(self.yarn_scale) + 1.0 if self.yarn_scale > 1.0 else 1.0
        self._cos_cached = None
        self._sin_cached = None


@register_position("yarn")
class YaRNEmbedding(torch.nn.Module):
    """Embedding-level YaRN wrapper (dropout-only when applied to Q/K)."""

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 8192,
        rope_theta: float = 10000.0,
        yarn_scale: float = 2.0,
        original_max_len: int = 512,
        **kwargs,
    ):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=dropout)
        self.d_model = d_model
        self.max_len = max_len
        self.rope_theta = rope_theta
        self.yarn_scale = yarn_scale
        self.original_max_len = original_max_len
        self.cache = YaRNRotaryCache(
            d_model, max_len=max_len, theta=rope_theta,
            yarn_scale=yarn_scale, original_max_len=original_max_len,
        )

    def forward(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        return self.dropout(self.cache.apply_rotary(x, position_offset=position_offset))
