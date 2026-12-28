import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_impl.norm import RMSNorm


def sinkhorn_knopp(log_alpha: torch.Tensor, n_iters: int = 10, eps: float = 1e-8) -> torch.Tensor:
    """Project arbitrary square matrices onto the Birkhoff polytope (doubly stochastic matrices).

    Args:
        log_alpha: tensor of shape (..., n, n)
        n_iters: number of alternating row/column normalization iterations
    Returns:
        Doubly stochastic matrices of shape (..., n, n) with row and column sums ~ 1.0
    """
    orig_dtype = log_alpha.dtype
    x = log_alpha.float()
    # Subtract max for numerical stability before exp
    x = x - x.amax(dim=(-2, -1), keepdim=True)
    M = torch.exp(x).clamp_min(eps)
    for _ in range(n_iters):
        M = M / (M.sum(dim=-1, keepdim=True) + eps)
        M = M / (M.sum(dim=-2, keepdim=True) + eps)
    return M.to(orig_dtype)


class HyperConnectionStreamAdapter(nn.Module):
    """Expands single residual stream (B, T, D) to n parallel streams (B, T, n, D) and collapses back."""

    def __init__(self, d_model: int, expansion_rate: int = 4):
        super().__init__()
        self.d_model = d_model
        self.expansion_rate = expansion_rate
        self.collapse_weights = nn.Parameter(torch.full((expansion_rate,), 1.0 / expansion_rate))

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, D) -> (B, T, n, D)
        return x.unsqueeze(-2).expand(-1, -1, self.expansion_rate, -1).contiguous()

    def collapse(self, h: torch.Tensor) -> torch.Tensor:
        # (B, T, n, D) -> (B, T, D)
        w = F.softmax(self.collapse_weights, dim=0).to(h.dtype)
        return torch.einsum("btnd,n->btd", h, w)


class ManifoldHyperConnection(nn.Module):
    """Manifold-Constrained Hyper-Connection (mHC) for a single sublayer.

    Maintains n parallel residual streams (B, T, n, D) and mixes them via
    a doubly-stochastic matrix H_res projected onto the Birkhoff polytope using
    Sinkhorn-Knopp iterations, preserving signal norms across deep networks.
    """

    def __init__(
        self,
        d_model: int,
        expansion_rate: int = 4,
        sinkhorn_iters: int = 10,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n = expansion_rate
        self.sinkhorn_iters = sinkhorn_iters

        flat_dim = self.n * d_model
        self.norm = RMSNorm(flat_dim)

        # Dynamic linear projections producing pre (n), post (n), and res (n*n) coefficients
        self.phi_pre = nn.Linear(flat_dim, self.n, bias=False)
        self.phi_post = nn.Linear(flat_dim, self.n, bias=False)
        self.phi_res = nn.Linear(flat_dim, self.n * self.n, bias=False)

        # Small dynamic gating scales initialized near 0 so training starts smoothly
        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        # Static biases: H_pre selects stream (layer_idx % n), H_post writes uniformly, H_res starts near identity
        init_pre = torch.full((self.n,), -1.0)
        init_pre[layer_idx % self.n] = 1.0
        self.b_pre = nn.Parameter(init_pre)
        self.b_post = nn.Parameter(torch.zeros(self.n))
        self.b_res = nn.Parameter(torch.eye(self.n) * 3.0)

    def width_connection(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute sublayer input and residual mixing weights from stream tensor h of shape (B, T, n, D)."""
        B, T, n, D = h.shape
        h_flat = self.norm(h.reshape(B, T, n * D))

        h_pre = torch.sigmoid(self.alpha_pre * self.phi_pre(h_flat) + self.b_pre)  # (B, T, n)
        h_post = 2.0 * torch.sigmoid(self.alpha_post * self.phi_post(h_flat) + self.b_post)  # (B, T, n)
        raw_res = (self.alpha_res * self.phi_res(h_flat)).view(B, T, n, n) + self.b_res
        h_res = sinkhorn_knopp(raw_res, n_iters=self.sinkhorn_iters)  # (B, T, n, n), doubly stochastic

        sublayer_in = torch.einsum("btn,btnd->btd", h_pre.to(h.dtype), h)
        return sublayer_in, h_res.to(h.dtype), h_post.to(h.dtype)

    def depth_connection(
        self,
        h: torch.Tensor,
        sublayer_out: torch.Tensor,
        h_res: torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        """Mix residual streams via H_res and write sublayer_out via H_post."""
        mixed = torch.einsum("btij,btjd->btid", h_res, h)
        return mixed + h_post.unsqueeze(-1) * sublayer_out.unsqueeze(-2)

    def get_last_mixing_matrix(self, h: torch.Tensor) -> torch.Tensor:
        """Helper returning H_res (B, T, n, n) for inspection/testing."""
        _, h_res, _ = self.width_connection(h)
        return h_res
