import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .linear import QuantizedLinear
from .rtn import _should_skip


def _fake_quant_group(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    out_f, in_f = w.shape
    gs = min(group_size, in_f)
    pad = (gs - (in_f % gs)) % gs
    wp = F.pad(w.float(), (0, pad)) if pad else w.float()
    ng = wp.size(1) // gs
    wg = wp.view(out_f, ng, gs)
    if bits == 8:
        scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(wg / scale), -127, 127) * scale
    else:
        w_min = wg.amin(dim=-1, keepdim=True)
        w_max = wg.amax(dim=-1, keepdim=True)
        scale = ((w_max - w_min) / 15.0).clamp_min(1e-8)
        q = torch.clamp(torch.round((wg - w_min) / scale), 0, 15) * scale + w_min
    return q.view(out_f, wp.size(1))[:, :in_f]


@torch.no_grad()
def quantize_model_awq(
    model: nn.Module,
    calib_inputs: list[torch.Tensor],
    bits: int = 4,
    group_size: int = 128,
    n_grid: int = 20,
    skip_modules: tuple[str, ...] = ("output_layer", "embedding", "router", "halting_proj", "v_head"),
    device: str | torch.device = "cpu",
    inplace: bool = False,
) -> nn.Module:
    """Activation-Aware Weight Quantization (AWQ, Lin et al., 2023).

    Collects per-channel input activation magnitudes from calibration batches,
    searches for optimal channel scaling exponent alpha in [0, 1] minimizing
    quantization output error, and packs into QuantizedLinear modules.
    """
    target = model if inplace else copy.deepcopy(model)
    target.eval().to(device)

    linear_modules: dict[str, nn.Linear] = {}
    act_sums: dict[str, torch.Tensor] = {}
    act_counts: dict[str, int] = {}
    hooks = []

    def make_hook(name: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float()
            x_flat = x.reshape(-1, x.size(-1))
            mag = x_flat.abs().mean(dim=0)
            if name not in act_sums:
                act_sums[name] = mag.clone()
                act_counts[name] = 1
            else:
                act_sums[name] += mag
                act_counts[name] += 1
        return _hook

    for name, module in target.named_modules():
        if isinstance(module, nn.Linear) and not _should_skip(name, skip_modules) and module.in_features >= 2:
            linear_modules[name] = module
            hooks.append(module.register_forward_hook(make_hook(name)))

    for batch in calib_inputs:
        x = batch.to(device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        mask = target.generate_causal_mask(x.size(1), device) if hasattr(target, "generate_causal_mask") else None
        target(x, mask=mask)

    for h in hooks:
        h.remove()

    # Grid search optimal alpha per linear layer
    for name, module in linear_modules.items():
        if name not in act_sums:
            ql = QuantizedLinear.from_float(module, bits=bits, group_size=group_size)
        else:
            x_scale = (act_sums[name] / act_counts[name]).clamp_min(1e-5)
            w = module.weight.data.float()
            best_err = float("inf")
            best_scales = torch.ones_like(x_scale)
            # Use x_scale diagonal energy proxy || (Q(W*s)/s - W) * x_scale ||_F^2
            for ratio_i in range(n_grid + 1):
                alpha = ratio_i / n_grid
                s = x_scale.pow(alpha)
                s = s / (s.max().sqrt() * s.min().sqrt() + 1e-8)
                s = s.clamp(min=1e-4, max=1e4)
                w_q = _fake_quant_group(w * s.unsqueeze(0), bits=bits, group_size=group_size) / s.unsqueeze(0)
                err = (((w - w_q) * x_scale.unsqueeze(0)) ** 2).mean().item()
                if err < best_err:
                    best_err = err
                    best_scales = s
            ql = QuantizedLinear.from_float(module, bits=bits, group_size=group_size, channel_scales=best_scales)

        parent_name, _, attr = name.rpartition(".")
        parent = target.get_submodule(parent_name) if parent_name else target
        setattr(parent, attr, ql)

    return target
