import copy
import torch
import torch.nn as nn
from .linear import QuantizedLinear


def _should_skip(name: str, skip_modules: tuple[str, ...]) -> bool:
    return any(s in name for s in skip_modules)


def quantize_model_rtn(
    model: nn.Module,
    bits: int = 8,
    group_size: int = 128,
    skip_modules: tuple[str, ...] = ("output_layer", "embedding", "router", "halting_proj", "v_head"),
    inplace: bool = False,
) -> nn.Module:
    """Round-to-Nearest (RTN) group-wise weight-only quantization (INT8 or INT4)."""
    target = model if inplace else copy.deepcopy(model)
    replacements = []
    for name, module in target.named_modules():
        if isinstance(module, nn.Linear) and not _should_skip(name, skip_modules):
            if module.in_features >= 2:
                replacements.append((name, module))

    for name, module in replacements:
        parent_name, _, attr = name.rpartition(".")
        parent = target.get_submodule(parent_name) if parent_name else target
        setattr(parent, attr, QuantizedLinear.from_float(module, bits=bits, group_size=group_size))

    return target
