import torch
import torch.nn as nn
import torch.nn.functional as F
from . import register_attention
from transformer_impl.norm import RMSNorm


@register_attention("gated_deltanet")
class GatedDeltaNet(nn.Module):
    """Gated DeltaNet linear-time associative memory layer (Yang et al., 2024/2025).

    Update rule:
        S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
        o_t = S_t * q_t
    with L2-normalized q/k, short causal depthwise convolutions, gated RMSNorm,
    and O(1) per-token RecurrentStateCache decoding.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        d_conv: int = 4,
        dropout: float = 0.1,
        num_v_heads: int | None = None,
        **kwargs,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads
        self.head_dim = d_model // num_heads
        self.v_head_dim = d_model // self.num_v_heads
        self.d_conv = d_conv
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, self.num_v_heads * self.v_head_dim, bias=False)
        self.a_proj = nn.Linear(d_model, self.num_v_heads, bias=True)  # forget gate alpha_t
        self.b_proj = nn.Linear(d_model, self.num_v_heads, bias=True)  # delta lr beta_t
        self.g_proj = nn.Linear(d_model, self.num_v_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_v_heads * self.v_head_dim, d_model, bias=False)

        # Initialize forget gate bias positively so memory persists early in training
        nn.init.constant_(self.a_proj.bias, 2.0)
        nn.init.constant_(self.b_proj.bias, 0.0)

        self.conv_q = nn.Conv1d(d_model, d_model, kernel_size=d_conv, padding=d_conv - 1, groups=d_model, bias=True)
        self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=d_conv, padding=d_conv - 1, groups=d_model, bias=True)
        self.conv_v = nn.Conv1d(
            self.num_v_heads * self.v_head_dim,
            self.num_v_heads * self.v_head_dim,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.num_v_heads * self.v_head_dim, bias=True,
        )
        self.norm = RMSNorm(self.v_head_dim)

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d, prev_state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, C)
        T = x.size(1)
        x_t = x.transpose(-1, -2)
        pad_len = self.d_conv - 1
        if pad_len == 0:
            return F.silu(conv(x_t)[:, :, :T].transpose(-1, -2)), x_t[:, :, :0]
        if prev_state is not None:
            conv_in = torch.cat([prev_state, x_t], dim=-1)
            new_state = conv_in[:, :, -pad_len:]
            out = F.conv1d(conv_in, conv.weight, bias=conv.bias, groups=conv.groups)
        else:
            new_state = F.pad(x_t, (max(0, pad_len - T), 0))[:, :, -pad_len:]
            out = conv(x_t)[:, :, :T]
        return F.silu(out.transpose(-1, -2)), new_state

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
        B, T, _ = x.shape
        cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import RecurrentStateCache
            cache = past_key_value if past_key_value is not None else RecurrentStateCache()

        prev_cq = cache.states.get("conv_q") if cache is not None else None
        prev_ck = cache.states.get("conv_k") if cache is not None else None
        prev_cv = cache.states.get("conv_v") if cache is not None else None

        q, new_cq = self._causal_conv(self.q_proj(x), self.conv_q, prev_cq)
        k, new_ck = self._causal_conv(self.k_proj(x), self.conv_k, prev_ck)
        v, new_cv = self._causal_conv(self.v_proj(x), self.conv_v, prev_cv)

        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_v_heads, self.v_head_dim)

        # Match head counts if num_v_heads > num_heads
        if self.num_v_heads != self.num_heads:
            if self.num_v_heads % self.num_heads == 0:
                rep = self.num_v_heads // self.num_heads
                q = q.repeat_interleave(rep, dim=2)
                k = k.repeat_interleave(rep, dim=2)
            else:
                q = q[:, :, : self.num_v_heads]
                k = k[:, :, : self.num_v_heads]

        # L2 normalization for stable delta rule updates
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        v_f = v.float()

        alpha = torch.sigmoid(self.a_proj(x).float())  # (B, T, H_v)
        beta = torch.sigmoid(self.b_proj(x).float())   # (B, T, H_v)

        if cache is not None and "delta_state" in cache.states:
            S = cache.states["delta_state"].float()
        else:
            S = torch.zeros(B, self.num_v_heads, self.v_head_dim, self.head_dim, device=x.device, dtype=torch.float32)

        outputs = []
        for t in range(T):
            a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            b_t = beta[:, t].unsqueeze(-1)                 # (B, H, 1)
            k_t = k[:, t]                                  # (B, H, D_k)
            v_t = v_f[:, t]                                # (B, H, D_v)
            q_t = q[:, t]                                  # (B, H, D_k)

            S = a_t * S
            kv_mem = (S * k_t.unsqueeze(-2)).sum(dim=-1)   # (B, H, D_v)
            delta = b_t * (v_t - kv_mem)                   # (B, H, D_v)
            S = S + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
            o_t = (S * q_t.unsqueeze(-2)).sum(dim=-1)      # (B, H, D_v)
            outputs.append(o_t)

        out_h = torch.stack(outputs, dim=1).to(x.dtype)    # (B, T, H_v, D_v)
        gate = F.silu(self.g_proj(x).view(B, T, self.num_v_heads, self.v_head_dim))
        out_h = self.norm(out_h) * gate
        out = self.o_proj(self.dropout(out_h.reshape(B, T, self.num_v_heads * self.v_head_dim)))

        if cache is not None:
            detach = not self.training
            cache.update(
                T,
                conv_q=new_cq.detach() if detach else new_cq,
                conv_k=new_ck.detach() if detach else new_ck,
                conv_v=new_cv.detach() if detach else new_cv,
                delta_state=S.to(x.dtype).detach() if detach else S.to(x.dtype),
            )
        if use_cache:
            return out, cache
        return out
