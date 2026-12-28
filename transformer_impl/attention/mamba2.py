import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import register_attention
from transformer_impl.norm import RMSNorm


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Compute stable segment sum for 1-semiseparable SSD matrix.

    Args:
        x: (..., C)
    Returns:
        (..., C, C) where entry (i, j) = sum_{k=j+1}^{i} x_k for i >= j, else -inf
    """
    C = x.size(-1)
    x_exp = x.unsqueeze(-1).expand(*x.shape, C)
    mask = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1)
    x_exp = x_exp.masked_fill(~mask, 0.0)
    x_segsum = torch.cumsum(x_exp, dim=-2)
    mask_tri = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=0)
    return x_segsum.masked_fill(~mask_tri, float("-inf"))


@register_attention("mamba2")
class Mamba2Block(nn.Module):
    """Mamba-2 block using Structured State Space Duality (SSD) chunked algorithm.

    Features parallel [z, x, B, C, dt] projection, scalar per-head decay,
    chunked intra-block matmul + inter-block state recurrence, and O(1)
    recurrent step decoding with RecurrentStateCache.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand_factor: int = 2,
        d_conv: int = 4,
        headdim: int = 32,
        ngroups: int = 1,
        chunk_size: int = 64,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand_factor
        self.d_inner = d_model * expand_factor
        self.d_conv = d_conv
        self.chunk_size = max(1, chunk_size)
        self.dropout = nn.Dropout(dropout)

        # Ensure headdim evenly divides d_inner even for small test configs
        if self.d_inner % headdim != 0:
            headdim = math.gcd(self.d_inner, headdim)
            if headdim < 4:
                for cand in (32, 16, 8, 4, 2, 1):
                    if self.d_inner % cand == 0:
                        headdim = cand
                        break
        self.headdim = headdim
        self.nheads = self.d_inner // self.headdim
        self.ngroups = max(1, min(ngroups, self.nheads))
        while self.nheads % self.ngroups != 0:
            self.ngroups -= 1

        self.conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        d_in_proj = self.d_inner + self.conv_dim + self.nheads  # z + [x, B, C] + dt
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.conv_dim,
            bias=True,
        )

        # Initialize dt bias nicely and A_log negative
        self.dt_bias = nn.Parameter(torch.full((self.nheads,), -2.0))
        A = torch.arange(1, self.nheads + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.nheads))

        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _ssd_chunked(
        self,
        x: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        initial_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Minimal exact SSD chunked scan.

        Args:
            x: (B, T, H, P) - dt-scaled inputs
            A: (B, T, H)    - negative log-decay per step (dt * (-exp(A_log)))
            B: (B, T, H, N) - input state matrices (expanded across groups)
            C: (B, T, H, N) - output state matrices (expanded across groups)
        Returns:
            Y: (B, T, H, P)
            final_state: (B, H, P, N)
        """
        batch, seq_len, nheads, headdim = x.shape
        d_state = B.size(-1)
        cs = self.chunk_size

        pad = (cs - seq_len % cs) % cs
        if pad > 0:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
            A = F.pad(A, (0, 0, 0, pad))
            B = F.pad(B, (0, 0, 0, 0, 0, pad))
            C = F.pad(C, (0, 0, 0, 0, 0, pad))

        T_pad = x.size(1)
        nchunks = T_pad // cs

        x_c = x.view(batch, nchunks, cs, nheads, headdim).permute(0, 3, 1, 2, 4)  # (B, H, C, L, P)
        A_c = A.view(batch, nchunks, cs, nheads).permute(0, 3, 1, 2)            # (B, H, C, L)
        B_c = B.view(batch, nchunks, cs, nheads, d_state).permute(0, 3, 1, 2, 4)  # (B, H, C, L, N)
        C_c = C.view(batch, nchunks, cs, nheads, d_state).permute(0, 3, 1, 2, 4)  # (B, H, C, L, N)

        A_cumsum = torch.cumsum(A_c.float(), dim=-1)  # (B, H, C, L) keep decay in fp32
        mat_dtype = x.dtype

        # 1. Intra-chunk (diagonal blocks) — matmuls run on bf16/fp16 Tensor Cores
        L = torch.exp(_segsum(A_c.float())).to(mat_dtype)  # (B, H, C, L, L)
        cb = torch.matmul(C_c, B_c.transpose(-1, -2))
        Y_diag = torch.matmul(cb * L, x_c)  # (B, H, C, L, P)

        # 2. Chunk states: H_chunk = sum_l exp(A_end - A_l) * x_l * B_l^T
        decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum).to(mat_dtype)  # (B, H, C, L)
        states_local = torch.einsum("bhclp,bhcln,bhcl->bhcpn", x_c, B_c, decay_states)

        # 3. Inter-chunk recurrence (only nchunks steps)
        state = (
            initial_states.to(mat_dtype)
            if initial_states is not None
            else torch.zeros(batch, nheads, headdim, d_state, device=x.device, dtype=mat_dtype)
        )
        prev_states = []
        chunk_decays = torch.exp(A_cumsum[..., -1]).to(mat_dtype)  # (B, H, C)
        for c in range(nchunks):
            prev_states.append(state)
            state = state * chunk_decays[:, :, c, None, None] + states_local[:, :, c]
        prev_states_t = torch.stack(prev_states, dim=2)  # (B, H, C, P, N)

        # 4. Off-diagonal contribution from previous chunk states
        state_decay_out = torch.exp(A_cumsum).to(mat_dtype)  # (B, H, C, L)
        Y_off = torch.einsum("bhcln,bhcpn,bhcl->bhclp", C_c, prev_states_t, state_decay_out)

        Y = Y_diag + Y_off  # (B, H, C, L, P)
        Y = Y.permute(0, 2, 3, 1, 4).contiguous().view(batch, T_pad, nheads, headdim)
        if pad > 0:
            Y = Y[:, :seq_len]
        return Y, state

    def _expand_groups(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B, T, ngroups, d_state) -> (B, T, nheads, d_state)
        if self.ngroups == self.nheads:
            return t
        repeats = self.nheads // self.ngroups
        return t.unsqueeze(3).expand(-1, -1, -1, repeats, -1).reshape(t.size(0), t.size(1), self.nheads, self.d_state)

    def _forward_recurrent(self, x_h, A_dt, B_h, C_h, state):
        # Exact token-by-token recurrence (used for single-token cached decode)
        batch, seq_len, nheads, headdim = x_h.shape
        ys = []
        for t in range(seq_len):
            decay = torch.exp(A_dt[:, t]).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            kv = x_h[:, t].unsqueeze(-1) * B_h[:, t].unsqueeze(-2)     # (B, H, P, N)
            state = state * decay + kv
            y_t = (state * C_h[:, t].unsqueeze(-2)).sum(-1)            # (B, H, P)
            ys.append(y_t)
        return torch.stack(ys, dim=1), state

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_key_value=None,
        use_cache: bool = False,
        position_offset: int = 0,
        rotary_emb=None,
        alibi_bias: torch.Tensor | None = None,
    ):
        batch, seq_len, _ = x.shape
        proj = self.in_proj(x)
        z, xBC, dt = torch.split(proj, [self.d_inner, self.conv_dim, self.nheads], dim=-1)

        cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import RecurrentStateCache
            cache = past_key_value if past_key_value is not None else RecurrentStateCache()

        # Causal depthwise conv1d
        xBC_t = xBC.transpose(-1, -2)  # (B, conv_dim, T)
        pad_len = self.d_conv - 1
        if cache is not None and "conv_state" in cache.states:
            prev_conv = cache.states["conv_state"]
            x_conv_in = torch.cat([prev_conv, xBC_t], dim=-1)
            new_conv_state = x_conv_in[:, :, -pad_len:] if pad_len > 0 else prev_conv
            xBC_conv = F.conv1d(x_conv_in, self.conv1d.weight, bias=self.conv1d.bias, groups=self.conv_dim)
        else:
            new_conv_state = F.pad(xBC_t, (max(0, pad_len - seq_len), 0))[:, :, -pad_len:] if pad_len > 0 else xBC_t[:, :, :0]
            xBC_conv = self.conv1d(xBC_t)[:, :, :seq_len]
        xBC_conv = F.silu(xBC_conv.transpose(-1, -2))

        x_ssm, B_g, C_g = torch.split(
            xBC_conv,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        x_h = x_ssm.view(batch, seq_len, self.nheads, self.headdim)
        B_h = self._expand_groups(B_g.view(batch, seq_len, self.ngroups, self.d_state))
        C_h = self._expand_groups(C_g.view(batch, seq_len, self.ngroups, self.d_state))

        dt_sp = F.softplus(dt + self.dt_bias)  # (B, T, H)
        A = -torch.exp(self.A_log.float()).to(x.dtype)  # (H,)
        A_dt = dt_sp * A.view(1, 1, self.nheads)
        x_dt = x_h * dt_sp.unsqueeze(-1)

        init_state = None
        if cache is not None and "ssm_state" in cache.states:
            init_state = cache.states["ssm_state"]

        # Use active dtype (bf16 on Tensor Cores) for matmuls, keeping decay A_dt in fp32
        orig_dtype = x.dtype
        if seq_len == 1 and init_state is not None:
            y_h, final_state = self._forward_recurrent(
                x_dt.float(), A_dt.float(), B_h.float(), C_h.float(), init_state.float(),
            )
            y_h = y_h.to(orig_dtype)
            final_state = final_state.to(orig_dtype)
        else:
            y_h, final_state = self._ssd_chunked(x_dt, A_dt.float(), B_h, C_h, initial_states=init_state)
        # Skip connection D * x
        y_h = y_h + x_h * self.D.view(1, 1, self.nheads, 1)
        y = y_h.reshape(batch, seq_len, self.d_inner)

        # Gated RMSNorm
        y = self.norm(y * F.silu(z))
        out = self.out_proj(self.dropout(y))

        if cache is not None:
            cache.update(
                seq_len,
                conv_state=new_conv_state.detach() if not self.training else new_conv_state,
                ssm_state=final_state.to(orig_dtype).detach() if not self.training else final_state.to(orig_dtype),
            )
        if use_cache:
            return out, cache
        return out
