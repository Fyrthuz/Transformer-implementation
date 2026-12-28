import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact NormalFloat 4-bit (NF4) quantile codebook from QLoRA (Dettmers et al., 2023)
NF4_LEVELS = torch.tensor([
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
], dtype=torch.float32)


def quantize_nf4(weight: torch.Tensor, block_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], int]:
    """Quantize a tensor to packed 4-bit NormalFloat (NF4) with block-wise absmax scaling."""
    orig_shape = tuple(weight.shape)
    flat = weight.detach().float().reshape(-1)
    numel = flat.numel()
    bs = max(2, block_size + (block_size % 2))
    pad = (bs - (numel % bs)) % bs
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, bs)
    absmax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    normed = (blocks / absmax).clamp(-1.0, 1.0)

    levels = NF4_LEVELS.to(device=weight.device)
    # Find nearest NF4 quantile index (0..15)
    idx = torch.argmin((normed.unsqueeze(-1) - levels).abs(), dim=-1).to(torch.uint8)
    idx_flat = idx.reshape(-1)
    packed = (idx_flat[0::2] & 0x0F) | ((idx_flat[1::2] & 0x0F) << 4)
    return packed, absmax.squeeze(-1).to(torch.float16), orig_shape, numel


def dequantize_nf4(
    packed: torch.Tensor,
    absmax: torch.Tensor,
    orig_shape: tuple[int, ...],
    numel: int,
    block_size: int = 64,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    levels = NF4_LEVELS.to(device=packed.device, dtype=torch.float32)
    low = (packed & 0x0F).long()
    high = ((packed >> 4) & 0x0F).long()
    idx = torch.stack([low, high], dim=-1).reshape(-1)
    bs = max(2, block_size + (block_size % 2))
    vals = levels[idx].view(-1, bs) * absmax.float().unsqueeze(-1)
    return vals.reshape(-1)[:numel].view(*orig_shape).to(dtype)


class QLoRALinear(nn.Module):
    """Pure-PyTorch QLoRA Linear layer: frozen NF4-quantized base + trainable LoRA adapters."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        block_size: int = 64,
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 0.0
        self.block_size = block_size
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        packed, absmax, orig_shape, numel = quantize_nf4(base_linear.weight.data, block_size=block_size)
        self.register_buffer("nf4_weight", packed)
        self.register_buffer("nf4_absmax", absmax)
        self._orig_shape = orig_shape
        self._numel = numel

        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.data.detach().clone())
        else:
            self.register_buffer("bias", None)

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def get_delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def dequantize_base(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_nf4(
            self.nf4_weight, self.nf4_absmax, self._orig_shape, self._numel,
            block_size=self.block_size, dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_base = self.dequantize_base(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        base_out = F.linear(x, w_base, bias)
        if self.r == 0:
            return base_out
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling
        return base_out + lora_out

    def memory_bytes_base(self) -> int:
        return self.nf4_weight.numel() * self.nf4_weight.element_size() + self.nf4_absmax.numel() * self.nf4_absmax.element_size()
