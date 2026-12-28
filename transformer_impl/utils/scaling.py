"""Automatic training budget & scaling law calculator (Chinchilla / MoE-active / Data-constrained)."""
import math
import torch
from transformer_impl.ffn.deepseek_moe import DeepSeekMoE
from transformer_impl.ffn.moe import MixtureOfExperts
from transformer_impl.ffn.expert_choice_moe import ExpertChoiceMoE


def analyze_model_params(model: torch.nn.Module) -> dict[str, int]:
    """Compute total, active-per-token (MoE aware), and loop-equivalent parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    inactive_params = 0

    for m in model.modules():
        if isinstance(m, DeepSeekMoE):
            routed = m.w13.numel() + m.w2.numel()
            inactive_frac = 1.0 - (m.top_k / max(m.num_experts, 1))
            inactive_params += int(routed * inactive_frac)
        elif isinstance(m, (MixtureOfExperts, ExpertChoiceMoE)):
            routed = sum(p.numel() for p in m.experts.parameters())
            inactive_frac = 1.0 - (m.top_k / max(m.num_experts, 1))
            inactive_params += int(routed * inactive_frac)

    active_params = max(1, total_params - inactive_params)
    num_loops = 1
    if getattr(model, "looped_core", None) is not None:
        num_loops = getattr(model.looped_core, "num_loops", 1)

    compute_equiv = active_params
    if num_loops > 1 and getattr(model, "looped_core", None) is not None:
        core_active = 0
        for p in model.looped_core.core_layers.parameters():
            core_active += p.numel()
        compute_equiv = active_params + int(core_active * (num_loops - 1) * (active_params / max(total_params, 1)))

    return {
        "total_params": total_params,
        "active_params": active_params,
        "compute_equiv_params": compute_equiv,
    }


def estimate_dataset_tokens(train_data: list, pad_token_id: int = 0) -> int:
    """Estimate total non-padding tokens in train_data."""
    if not train_data:
        return 0
    total = 0
    for item in train_data:
        if isinstance(item, dict):
            ids = item.get("input_ids") or item.get("text") or item.get("prompt_ids") or []
            mask = item.get("attention_mask")
            if mask is not None and isinstance(mask, (list, tuple)):
                total += sum(1 for m in mask if m)
            elif isinstance(ids, (list, tuple)):
                total += sum(1 for t in ids if t != pad_token_id)
            elif torch.is_tensor(ids):
                total += int((ids != pad_token_id).sum().item())
        elif isinstance(item, (list, tuple)):
            total += sum(1 for t in item if t != pad_token_id)
        elif torch.is_tensor(item):
            total += int((item != pad_token_id).sum().item())
    return total


def compute_training_budget(
    model: torch.nn.Module,
    dataset_output,
    batch_size: int,
    accum_steps: int,
    max_seq_len: int,
    tokens_per_param: float | None = None,
    target_epochs: float | None = None,
    default_max_steps: int = 1000,
    max_epochs_warning: float = 4.0,
) -> dict:
    """Compute recommended max_steps & warmup_steps from parameter count and dataset tokens."""
    p_info = analyze_model_params(model)
    total_params = p_info["total_params"]
    active_params = p_info["active_params"]
    compute_equiv = p_info["compute_equiv_params"]

    train_data = getattr(dataset_output, "train_data", []) or []
    pad_id = getattr(dataset_output, "pad_token_id", 0)
    ds_tokens = estimate_dataset_tokens(train_data, pad_token_id=pad_id)
    n_samples = max(len(train_data), 1)
    eff_batch = max(1, batch_size * accum_steps)
    steps_per_epoch = max(1, math.ceil(n_samples / eff_batch))
    tokens_per_step = max(1, eff_batch * max_seq_len)

    if target_epochs is not None and target_epochs > 0:
        recommended_steps = max(1, int(round(steps_per_epoch * target_epochs)))
        target_tokens = recommended_steps * tokens_per_step
    elif tokens_per_param is not None and tokens_per_param > 0:
        target_tokens = int(round(active_params * tokens_per_param))
        recommended_steps = max(1, math.ceil(target_tokens / tokens_per_step))
    else:
        recommended_steps = default_max_steps
        target_tokens = recommended_steps * tokens_per_step

    effective_epochs = (recommended_steps / steps_per_epoch) if steps_per_epoch > 0 else 0.0
    tokens_per_active = target_tokens / max(active_params, 1)
    recommended_warmup = max(5, min(2000, int(round(recommended_steps * 0.05))))

    warnings = []
    if effective_epochs > max_epochs_warning:
        warnings.append(
            f"Data-constrained warning: {effective_epochs:.1f} epochs > {max_epochs_warning:.1f} "
            f"(risk of memorization; consider adding more data)."
        )
    if tokens_per_param is not None and tokens_per_active < 10.0:
        warnings.append(
            f"Undertrained warning: {tokens_per_active:.2f} tokens/active_param "
            f"(Chinchilla optimal is ~20 tokens/param for pretraining)."
        )

    return {
        "total_params": total_params,
        "active_params": active_params,
        "compute_equiv_params": compute_equiv,
        "dataset_tokens": ds_tokens,
        "steps_per_epoch": steps_per_epoch,
        "tokens_per_step": tokens_per_step,
        "target_tokens": target_tokens,
        "recommended_steps": recommended_steps,
        "recommended_warmup_steps": recommended_warmup,
        "effective_epochs": effective_epochs,
        "tokens_per_active_param": tokens_per_active,
        "warnings": warnings,
    }
