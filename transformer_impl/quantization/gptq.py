import copy
import torch
import torch.nn as nn
from .linear import QuantizedLinear
from .rtn import _should_skip


def _quantize_col(w_col: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return torch.clamp(torch.round(w_col / scale), -127, 127) * scale
    return torch.clamp(torch.round((w_col - zero) / scale), 0, 15) * scale + zero


@torch.no_grad()
def _gptq_quantize_matrix(
    W: torch.Tensor,
    H: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    block_size: int = 128,
    damp_percent: float = 0.01,
) -> torch.Tensor:
    """Core GPTQ block-wise Hessian-guided column quantization (Frantar et al., 2022)."""
    W = W.clone().float()
    out_f, in_f = W.shape
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = damp_percent * torch.mean(torch.diag(H)).clamp_min(1e-6)
    diag = torch.arange(in_f, device=H.device)
    H[diag, diag] += damp

    try:
        H_inv = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(H_inv)
        H_inv = torch.linalg.cholesky(H_inv, upper=True)
    except RuntimeError:
        # Fallback if Hessian is near-singular on tiny synthetic calibration sets
        H_inv = torch.eye(in_f, device=H.device, dtype=torch.float32)

    Q = torch.zeros_like(W)
    gs = min(group_size, in_f)

    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]

        for j in range(count):
            col_idx = i1 + j
            if col_idx % gs == 0:
                g_end = min(col_idx + gs, in_f)
                wg = W[:, col_idx:g_end]
                if bits == 8:
                    scale = wg.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
                    zero = torch.zeros_like(scale)
                else:
                    w_min = wg.amin(dim=-1)
                    w_max = wg.amax(dim=-1)
                    scale = ((w_max - w_min) / 15.0).clamp_min(1e-8)
                    zero = w_min

            w = W1[:, j]
            d = Hinv1[j, j].clamp_min(1e-8)
            q = _quantize_col(w, scale, zero, bits)
            Q1[:, j] = q
            err = (w - q) / d
            W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
            Err1[:, j] = err

        Q[:, i1:i2] = Q1
        if i2 < in_f:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    return Q


@torch.no_grad()
def quantize_model_gptq(
    model: nn.Module,
    calib_inputs: list[torch.Tensor],
    bits: int = 4,
    group_size: int = 128,
    block_size: int = 128,
    damp_percent: float = 0.01,
    skip_modules: tuple[str, ...] = ("output_layer", "embedding", "router", "halting_proj", "v_head"),
    device: str | torch.device = "cpu",
    inplace: bool = False,
) -> nn.Module:
    """GPTQ second-order post-training weight quantization using Hessian inverse."""
    target = model if inplace else copy.deepcopy(model)
    target.eval().to(device)

    linear_modules: dict[str, nn.Linear] = {}
    hessians: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def make_hook(name: str, in_f: int):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float().reshape(-1, in_f)
            n = x.size(0)
            h_batch = (2.0 * (x.T @ x)) / max(n, 1)
            if name not in hessians:
                hessians[name] = h_batch
                counts[name] = 1
            else:
                total = counts[name] + 1
                hessians[name] = hessians[name] * (counts[name] / total) + h_batch / total
                counts[name] = total
        return _hook

    for name, module in target.named_modules():
        if isinstance(module, nn.Linear) and not _should_skip(name, skip_modules) and module.in_features >= 2:
            linear_modules[name] = module
            hooks.append(module.register_forward_hook(make_hook(name, module.in_features)))

    for batch in calib_inputs:
        x = batch.to(device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        mask = target.generate_causal_mask(x.size(1), device) if hasattr(target, "generate_causal_mask") else None
        target(x, mask=mask)

    for h in hooks:
        h.remove()

    for name, module in linear_modules.items():
        if name in hessians:
            w_gptq = _gptq_quantize_matrix(
                module.weight.data, hessians[name],
                bits=bits, group_size=group_size, block_size=block_size, damp_percent=damp_percent,
            )
            ql = QuantizedLinear.from_float(module, bits=bits, group_size=group_size, quantized_weight=w_gptq)
        else:
            ql = QuantizedLinear.from_float(module, bits=bits, group_size=group_size)
        parent_name, _, attr = name.rpartition(".")
        parent = target.get_submodule(parent_name) if parent_name else target
        setattr(parent, attr, ql)

    return target
