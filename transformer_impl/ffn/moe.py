import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import register_ffn


class _SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class _StandardExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _compute_routing_stats(
    probs: torch.Tensor,
    counts: torch.Tensor,
    aux_loss: torch.Tensor,
    z_loss: torch.Tensor,
    dropped_fraction: float = 0.0,
) -> dict[str, float]:
    mean_c = counts.float().mean()
    load_cv = float((counts.float().std(unbiased=False) / (mean_c + 1e-8)).item()) if counts.numel() > 1 else 0.0
    p_safe = probs.float().clamp_min(1e-9)
    entropy = float((-(p_safe * p_safe.log()).sum(dim=-1).mean()).item())
    return {
        "load_cv": load_cv,
        "routing_entropy": entropy,
        "dropped_fraction": float(dropped_fraction),
        "aux_loss": float(aux_loss.detach().item()) if torch.is_tensor(aux_loss) else float(aux_loss),
        "z_loss": float(z_loss.detach().item()) if torch.is_tensor(z_loss) else float(z_loss),
    }


@register_ffn("moe")
class MixtureOfExperts(nn.Module):
    """Vectorized Top-K Mixture of Experts with SwiGLU/Standard experts, Z-Loss, and routing stats."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        expert_type: str = "standard",
        router_z_loss_coef: float = 0.0,
        router_jitter: float = 0.0,
        capacity_factor: float | None = None,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.expert_type = expert_type
        self.router_z_loss_coef = router_z_loss_coef
        self.router_jitter = router_jitter
        self.capacity_factor = capacity_factor

        self.router = nn.Linear(d_model, num_experts, bias=False)
        expert_cls = _SwiGLUExpert if expert_type == "swiglu" else _StandardExpert
        self.experts = nn.ModuleList([expert_cls(d_model, d_ff, dropout=dropout) for _ in range(num_experts)])

        self.aux_loss = torch.tensor(0.0)
        self.z_loss = torch.tensor(0.0)
        self._last_stats: dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        N = x_flat.size(0)

        router_in = x_flat
        if self.training and self.router_jitter > 0.0:
            noise = torch.empty_like(router_in).uniform_(1.0 - self.router_jitter, 1.0 + self.router_jitter)
            router_in = router_in * noise

        logits = self.router(router_in)  # (N, E)
        probs = F.softmax(logits, dim=-1)
        topk_weights, topk_indices = torch.topk(logits, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_weights, dim=-1).to(x.dtype)

        # Vectorized sorted-token dispatch: one batched call per active expert
        flat_experts = topk_indices.reshape(-1)  # (N * K,)
        flat_tokens = torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.top_k).reshape(-1)
        flat_weights = topk_weights.reshape(-1)

        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]

        counts = torch.bincount(sorted_experts, minlength=self.num_experts)
        splits = counts.tolist()

        out = torch.zeros_like(x_flat)
        dropped = 0
        total_assignments = flat_experts.numel()
        capacity = (
            max(1, math.ceil(self.capacity_factor * total_assignments / self.num_experts))
            if self.capacity_factor is not None
            else None
        )

        offset = 0
        for e_idx, count in enumerate(splits):
            if count == 0:
                continue
            tok_slice = sorted_tokens[offset:offset + count]
            wt_slice = sorted_weights[offset:offset + count]
            offset += count

            if capacity is not None and count > capacity:
                dropped += count - capacity
                tok_slice = tok_slice[:capacity]
                wt_slice = wt_slice[:capacity]

            expert_out = self.experts[e_idx](x_flat.index_select(0, tok_slice))
            out.index_add_(0, tok_slice, expert_out * wt_slice.unsqueeze(-1))

        # Load-balancing auxiliary loss (Switch Transformer)
        frac = counts.float() / max(counts.sum().item(), 1.0)
        mean_probs = probs.float().mean(dim=0)
        self.aux_loss = (frac * mean_probs).sum() * self.num_experts

        # Router Z-loss for numerical stability
        log_z = torch.logsumexp(logits.float(), dim=-1)
        self.z_loss = (log_z ** 2).mean()

        dropped_frac = dropped / max(total_assignments, 1)
        self._last_stats = _compute_routing_stats(probs.detach(), counts.detach(), self.aux_loss, self.z_loss, dropped_frac)
        return out.view(B, T, D)

    def auxiliary_losses(self) -> list[torch.Tensor]:
        losses = [self.aux_loss]
        if self.router_z_loss_coef > 0.0:
            losses.append(self.router_z_loss_coef * self.z_loss)
        return losses

    def get_routing_stats(self) -> dict[str, float]:
        return dict(self._last_stats)
