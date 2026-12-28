import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (Hu et al., 2021) wrapping a frozen nn.Linear."""

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 0.0
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def get_delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        if self.merged or self.r == 0:
            return base_out
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge(self):
        if not self.merged and self.r > 0:
            self.base_linear.weight.data.add_(self.get_delta_weight().to(self.base_linear.weight.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged and self.r > 0:
            self.base_linear.weight.data.sub_(self.get_delta_weight().to(self.base_linear.weight.dtype))
            self.merged = False


class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (Liu et al., 2024).

    Decomposes adapted weight into trainable magnitude m and direction:
        W' = m * (W0 + (alpha/r) * B @ A) / ||W0 + (alpha/r) * B @ A||_row
    """

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 0.0
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Trainable per-output-channel magnitude initialized from base weight row norms
        self.magnitude = nn.Parameter(base_linear.weight.data.norm(p=2, dim=1, keepdim=True).clone())
        self._orig_weight_backup: torch.Tensor | None = None

    def _effective_weight(self) -> torch.Tensor:
        w = self.base_linear.weight + (self.lora_B @ self.lora_A) * self.scaling
        row_norm = w.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
        return self.magnitude * (w / row_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base_linear(x)
        w_eff = self._effective_weight()
        return F.linear(self.dropout(x) if self.training and isinstance(self.dropout, nn.Dropout) else x, w_eff, self.base_linear.bias)

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self._orig_weight_backup = self.base_linear.weight.data.clone()
            self.base_linear.weight.data.copy_(self._effective_weight().to(self.base_linear.weight.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged and self._orig_weight_backup is not None:
            self.base_linear.weight.data.copy_(self._orig_weight_backup)
            self._orig_weight_backup = None
            self.merged = False
