import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import register_ffn
from .moe import _compute_routing_stats


@register_ffn("deepseek_moe")
class DeepSeekMoE(nn.Module):
    """DeepSeekMoE / DeepSeek-V3 Mixture-of-Experts with zero-sync batched GPU dispatch.

    Key innovations:
    - Always-active fused Shared Experts capturing common knowledge.
    - Fine-grained Routed SwiGLU Experts stored as 3D batched parameters (E, D, 2*D_ff)
      and executed in parallel with 2 Tensor-Core torch.bmm calls (zero Python loop,
      zero .tolist() CUDA host sync during training).
    - Auxiliary-Loss-Free Load Balancing: maintains a dynamic per-expert bias
      used ONLY for top-k selection (not gating weights), updated post-step via
      expert_bias += bias_update_speed * sign(mean_count - count_e).
    - Optional router z-loss and capacity factor.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        num_shared_experts: int = 1,
        expert_d_ff: int | None = None,
        router_z_loss_coef: float = 0.001,
        aux_loss_free: bool = True,
        bias_update_speed: float = 0.001,
        capacity_factor: float | None = None,
        router_jitter: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.num_shared_experts = num_shared_experts
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else max(d_model, d_ff // 2)
        self.router_z_loss_coef = router_z_loss_coef
        self.aux_loss_free = aux_loss_free
        self.bias_update_speed = bias_update_speed
        self.capacity_factor = capacity_factor
        self.router_jitter = router_jitter
        self.dropout = nn.Dropout(dropout)

        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts))
        self.register_buffer("_last_expert_counts", torch.zeros(num_experts), persistent=False)
        self._has_pending_bias_update = False

        # Fused always-active shared experts
        if num_shared_experts > 0:
            shared_dim = self.expert_d_ff * num_shared_experts
            self.shared_w13 = nn.Linear(d_model, 2 * shared_dim, bias=False)
            self.shared_w2 = nn.Linear(shared_dim, d_model, bias=False)
        else:
            self.shared_w13 = None
            self.shared_w2 = None

        # Batched 3D routed SwiGLU experts (executes ALL experts in 2 torch.bmm calls)
        self.w13 = nn.Parameter(torch.empty(num_experts, d_model, 2 * self.expert_d_ff))
        self.w2 = nn.Parameter(torch.empty(num_experts, self.expert_d_ff, d_model))
        for e in range(num_experts):
            nn.init.kaiming_uniform_(self.w13[e], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[e], a=math.sqrt(5))

        self.aux_loss = torch.tensor(0.0)
        self.z_loss = torch.tensor(0.0)
        self._last_stats: dict[str, float] = {}
        self._last_dropped_frac: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.size(0)
        E = self.num_experts
        K = self.top_k

        # 1. Always-active fused shared experts
        if self.shared_w13 is not None:
            s1, s3 = self.shared_w13(x_flat).chunk(2, dim=-1)
            shared_out = self.dropout(self.shared_w2(self.dropout(F.silu(s1) * s3)))
        else:
            shared_out = torch.zeros_like(x_flat)

        # 2. Router scores (sigmoid affinity) + optional bias for selection ONLY
        router_in = x_flat
        if self.training and self.router_jitter > 0.0:
            noise = torch.empty_like(router_in).uniform_(1.0 - self.router_jitter, 1.0 + self.router_jitter)
            router_in = router_in * noise

        logits = self.router(router_in)  # (N, E)
        scores = torch.sigmoid(logits.float())
        selection_scores = (scores + self.expert_bias.float().unsqueeze(0)) if self.aux_loss_free else scores

        _, topk_indices = torch.topk(selection_scores, K, dim=-1)
        topk_weights = scores.gather(dim=-1, index=topk_indices)
        topk_weights = (topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)).to(x.dtype)

        # 3. Zero-sync sorted GPU dispatch into (E, cap, D) tensor
        M = N * K
        flat_e = topk_indices.reshape(-1)
        flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = topk_weights.reshape(-1)

        order = torch.argsort(flat_e)
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        counts = torch.bincount(sorted_e, minlength=E)
        offsets = torch.cumsum(counts, dim=0) - counts
        pos_in_e = torch.arange(M, device=x.device) - offsets[sorted_e]

        if self.training and N > 16:
            # Static capacity during training: ZERO host sync, torch.compile-friendly!
            cf = self.capacity_factor if self.capacity_factor is not None else 1.5
            cap = max(1, math.ceil(cf * M / E))
        else:
            # Exact capacity during eval / tiny batches / decode T=1 (never drops tokens)
            cap = max(1, min(M, int(counts.max().item())))

        valid = pos_in_e < cap
        v_e = sorted_e[valid]
        v_pos = pos_in_e[valid]
        v_tok = sorted_tok[valid]
        v_w = sorted_w[valid]

        expert_in = torch.zeros(E, cap, D, device=x.device, dtype=x.dtype)
        expert_in[v_e, v_pos] = x_flat[v_tok]

        # 4. Batched parallel SwiGLU execution across ALL experts in 2 Tensor-Core GEMMs
        h1, h3 = torch.bmm(expert_in, self.w13.to(x.dtype)).chunk(2, dim=-1)
        h = self.dropout(F.silu(h1) * h3)
        expert_out = self.dropout(torch.bmm(h, self.w2.to(x.dtype)))

        routed_out = torch.zeros_like(x_flat)
        routed_out.index_add_(0, v_tok, expert_out[v_e, v_pos] * v_w.unsqueeze(-1))

        # 5. Load-balancing bookkeeping (no GPU->CPU sync in hot path)
        if self.training and self.aux_loss_free:
            self._last_expert_counts = counts.detach().float()
            self._has_pending_bias_update = True

        if not self.aux_loss_free:
            frac = counts.float() / max(float(M), 1.0)
            probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-8)
            self.aux_loss = (frac * probs.mean(dim=0)).sum() * E
        else:
            self.aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)

        log_z = torch.logsumexp(logits.float(), dim=-1)
        self.z_loss = (log_z ** 2).mean()

        # Defer float stat extraction to get_routing_stats() when called at log_interval
        self._last_probs_det = (scores / (scores.sum(dim=-1, keepdim=True) + 1e-8)).detach()
        self._last_counts_det = counts.detach()
        self._last_dropped_count = (counts - cap).clamp_min(0).sum().detach()
        self._last_total_assignments = M

        return (shared_out + routed_out).view(B, T, D)

    @torch.no_grad()
    def update_load_balance_bias(self):
        """Post-step DeepSeek-V3 bias update for auxiliary-loss-free load balancing."""
        if not self.aux_loss_free or not self._has_pending_bias_update:
            return
        counts = self._last_expert_counts
        avg = counts.mean()
        delta = torch.sign(avg - counts) * self.bias_update_speed
        self.expert_bias.add_(delta.to(self.expert_bias.dtype))
        self._has_pending_bias_update = False

    def auxiliary_losses(self) -> list[torch.Tensor]:
        losses = []
        if not self.aux_loss_free:
            losses.append(self.aux_loss)
        if self.router_z_loss_coef > 0.0:
            losses.append(self.router_z_loss_coef * self.z_loss)
        return losses

    def get_routing_stats(self) -> dict[str, float]:
        if not hasattr(self, "_last_counts_det"):
            return dict(self._last_stats)
        dropped_frac = float(self._last_dropped_count.item()) / max(self._last_total_assignments, 1)
        stats = _compute_routing_stats(
            self._last_probs_det, self._last_counts_det, self.aux_loss, self.z_loss, dropped_frac,
        )
        stats["bias_std"] = float(self.expert_bias.float().std(unbiased=False).item())
        self._last_stats = stats
        return dict(stats)
