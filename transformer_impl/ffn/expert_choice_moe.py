import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import register_ffn
from .moe import _SwiGLUExpert, _StandardExpert, _compute_routing_stats


@register_ffn("expert_choice_moe")
class ExpertChoiceMoE(nn.Module):
    """Expert Choice MoE (Zhou et al., 2022).

    Each expert independently chooses its top-C tokens from the batch,
    guaranteeing perfect load balance by construction with zero auxiliary loss.
    For single-token / small causal autoregressive decoding (N < num_experts),
    automatically falls back to token-choice top-k routing so no token is dropped.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        capacity_factor: float | None = 1.0,
        expert_type: str = "swiglu",
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.capacity_factor = capacity_factor if capacity_factor is not None else 1.0

        self.router = nn.Linear(d_model, num_experts, bias=False)
        expert_cls = _SwiGLUExpert if expert_type == "swiglu" else _StandardExpert
        self.experts = nn.ModuleList([expert_cls(d_model, d_ff, dropout=dropout) for _ in range(num_experts)])
        self._last_stats: dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        N = x_flat.size(0)

        logits = self.router(x_flat)  # (N, E)
        probs = F.softmax(logits.float(), dim=-1)

        out = torch.zeros_like(x_flat)
        counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.long)

        # Causal-safe decode fallback when too few tokens are present (e.g., T=1 KV-cache step)
        if not self.training or N < self.num_experts:
            topk_w, topk_i = torch.topk(probs, self.top_k, dim=-1)
            topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-8)).to(x.dtype)
            for e_idx in range(self.num_experts):
                for k_slot in range(self.top_k):
                    mask = topk_i[:, k_slot] == e_idx
                    if mask.any():
                        counts[e_idx] += mask.sum()
                        out[mask] += topk_w[mask, k_slot].unsqueeze(-1) * self.experts[e_idx](x_flat[mask])
        else:
            # Expert Choice: each expert picks its top-C tokens from (E, N)
            capacity = min(N, max(1, math.ceil(self.capacity_factor * self.top_k * N / self.num_experts)))
            gate, token_indices = torch.topk(probs.transpose(0, 1), k=capacity, dim=-1)  # (E, C)
            gate = gate.to(x.dtype)
            for e_idx in range(self.num_experts):
                tok_idx = token_indices[e_idx]
                w = gate[e_idx].unsqueeze(-1)
                expert_out = self.experts[e_idx](x_flat.index_select(0, tok_idx))
                out.index_add_(0, tok_idx, expert_out * w)
                counts[e_idx] = capacity

        self._last_stats = _compute_routing_stats(
            probs.detach(),
            counts.detach(),
            torch.zeros((), device=x.device),
            torch.zeros((), device=x.device),
            0.0,
        )
        return out.view(B, T, D)

    def auxiliary_losses(self) -> list[torch.Tensor]:
        return []

    def get_routing_stats(self) -> dict[str, float]:
        return dict(self._last_stats)
