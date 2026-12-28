import os
import torch
import torch.nn as nn
from transformer_impl.config import PEFTConfig
from .lora import LoRALinear, DoRALinear
from .qlora import QLoRALinear


PEFT_CLASSES = (LoRALinear, DoRALinear, QLoRALinear)


def _matches_target(name: str, target_modules: list[str]) -> bool:
    leaf = name.rpartition(".")[2]
    return leaf in target_modules or any(name.endswith(t) for t in target_modules)


def apply_peft(model: nn.Module, peft_cfg: PEFTConfig) -> nn.Module:
    """Freeze base model and inject LoRA / DoRA / QLoRA adapters into target nn.Linear modules."""
    for p in model.parameters():
        p.requires_grad = False

    targets = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _matches_target(name, peft_cfg.target_modules):
            targets.append((name, module))

    method = peft_cfg.method.lower()
    for name, module in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if method == "lora":
            wrapped = LoRALinear(module, r=peft_cfg.r, alpha=peft_cfg.alpha, dropout=peft_cfg.dropout)
        elif method == "dora":
            wrapped = DoRALinear(module, r=peft_cfg.r, alpha=peft_cfg.alpha, dropout=peft_cfg.dropout)
        elif method == "qlora":
            wrapped = QLoRALinear(
                module, r=peft_cfg.r, alpha=peft_cfg.alpha,
                dropout=peft_cfg.dropout, block_size=peft_cfg.quant_block_size,
            )
        else:
            raise ValueError(f"Unknown PEFT method: {method}. Use 'lora', 'dora', or 'qlora'.")
        setattr(parent, attr, wrapped)

    trainable, total = count_trainable_parameters(model)
    pct = 100.0 * trainable / max(total, 1)
    print(f"  PEFT ({method.upper()}) applied to {len(targets)} modules | trainable: {trainable:,} / {total:,} ({pct:.2f}%)")
    return model


def count_trainable_parameters(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def merge_peft(model: nn.Module) -> nn.Module:
    for m in model.modules():
        if hasattr(m, "merge"):
            m.merge()
    return model


def unmerge_peft(model: nn.Module) -> nn.Module:
    for m in model.modules():
        if hasattr(m, "unmerge"):
            m.unmerge()
    return model


def get_peft_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if any(t in k for t in ("lora_A", "lora_B", "magnitude"))}


def save_peft_adapter(model: nn.Module, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save(get_peft_state_dict(model), path)


def load_peft_adapter(model: nn.Module, path: str, device: str | torch.device = "cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    return {"loaded": len(state), "unexpected": unexpected}
