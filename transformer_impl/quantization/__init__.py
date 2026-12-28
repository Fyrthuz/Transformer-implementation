import os
import torch
from .linear import QuantizedLinear
from .rtn import quantize_model_rtn
from .awq import quantize_model_awq
from .gptq import quantize_model_gptq


def save_quantized_model(model: torch.nn.Module, path: str, metadata: dict | None = None):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata or {}}, path)


def model_memory_bytes(model: torch.nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, QuantizedLinear):
            total += m.memory_bytes()
    for _, p in model.named_parameters():
        total += p.numel() * p.element_size()
    return total


__all__ = [
    "QuantizedLinear",
    "quantize_model_rtn",
    "quantize_model_awq",
    "quantize_model_gptq",
    "save_quantized_model",
    "model_memory_bytes",
]
