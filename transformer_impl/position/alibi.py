import math
import torch
from . import register_position


def get_alibi_slopes(num_heads: int) -> torch.Tensor:
    """Compute geometric ALiBi slopes per head (Press et al., 2021)."""
    def get_slopes_power_of_2(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(num_heads).is_integer():
        slopes = get_slopes_power_of_2(num_heads)
    else:
        closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
        slopes = get_slopes_power_of_2(closest_power_of_2)
        extra = get_alibi_slopes(2 * closest_power_of_2).tolist()
        slopes = slopes + extra[0::2][: num_heads - closest_power_of_2]
    return torch.tensor(slopes, dtype=torch.float32)


def build_alibi_bias(
    seq_len_q: int,
    seq_len_k: int,
    num_heads: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    position_offset: int = 0,
) -> torch.Tensor:
    """Build causal/relative ALiBi additive bias of shape (1, num_heads, T_q, T_k)."""
    slopes = get_alibi_slopes(num_heads).to(device=device, dtype=dtype).view(1, num_heads, 1, 1)
    q_pos = torch.arange(position_offset, position_offset + seq_len_q, device=device, dtype=dtype).unsqueeze(1)
    k_pos = torch.arange(0, seq_len_k, device=device, dtype=dtype).unsqueeze(0)
    # Distance = -(q_pos - k_pos) so past tokens get negative bias proportional to distance
    rel_pos = -(q_pos - k_pos).abs()
    return slopes * rel_pos.unsqueeze(0).unsqueeze(0)


@register_position("alibi")
class ALiBiEncoding(torch.nn.Module):
    """ALiBi applies linear attention biases inside attention layers; embedding step is dropout-only."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000, **kwargs):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x)
