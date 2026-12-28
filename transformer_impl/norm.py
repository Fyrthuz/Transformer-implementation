import torch
import torch.nn as nn

NORM_REGISTRY: dict[str, type[nn.Module]] = {}


def register_norm(name: str):
    def decorator(cls):
        NORM_REGISTRY[name] = cls
        return cls
    return decorator


def get_norm(name: str, d_model: int, eps: float = 1e-6) -> nn.Module:
    if name not in NORM_REGISTRY:
        raise ValueError(f"Unknown norm: {name}. Available: {list(NORM_REGISTRY.keys())}")
    return NORM_REGISTRY[name](d_model, eps=eps)


@register_norm("layernorm")
class LayerNormWrapper(nn.LayerNorm):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__(d_model, eps=eps)


@register_norm("rmsnorm")
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp32 variance for bf16/fp16 stability."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(orig_dtype) * self.weight.to(orig_dtype)
