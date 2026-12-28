import torch
import torch.nn.functional as F
from . import register_attention


@register_attention("mamba")
class MambaBlock(torch.nn.Module):
    def __init__(self, d_model, d_state=16, expand_factor=2, d_conv=4, dropout=0.1, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand_factor
        self.d_inner = d_model * expand_factor
        self.d_conv = d_conv
        self.dropout = torch.nn.Dropout(dropout)

        self.in_proj = torch.nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = torch.nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=False,
        )
        self.x_proj = torch.nn.Linear(self.d_inner, d_state * 2 + self.d_inner, bias=False)
        self.dt_proj = torch.nn.Linear(self.d_inner, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = torch.nn.Parameter(torch.log(A))
        self.D = torch.nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = torch.nn.Linear(self.d_inner, d_model, bias=False)

    def forward(
        self,
        x,
        mask=None,
        past_key_value=None,
        use_cache=False,
        position_offset=0,
        rotary_emb=None,
        alibi_bias=None,
    ):
        if past_key_value is not None or use_cache:
            return self._forward_cached(x, past_key_value=past_key_value, use_cache=use_cache)
        if self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, mask,
                use_reentrant=False, preserve_rng_state=False,
            )
        return self._forward_impl(x, mask)

    def _forward_impl(self, x, mask=None):
        B, T, _ = x.shape
        inp = self.in_proj(x)
        x_proj, z = inp.chunk(2, dim=-1)

        x_proj = x_proj.transpose(-1, -2)
        x_proj = self.conv1d(x_proj)[:, :, :T]
        x_proj = x_proj.transpose(-1, -2)
        x_proj = F.silu(x_proj)

        dt_x, B_proj, C_proj = self.x_proj(x_proj).split([self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_x))
        A = -torch.exp(self.A_log)
        deltaA = torch.exp(dt.unsqueeze(-1) * A)
        deltaB_u = dt.unsqueeze(-1) * B_proj.unsqueeze(2) * x_proj.unsqueeze(-1)

        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            h = deltaA[:, t] * h + deltaB_u[:, t]
            y = (h * C_proj[:, t].unsqueeze(1)).sum(-1) + self.D * x_proj[:, t]
            ys.append(y)
        y = torch.stack(ys, dim=1)
        y = y * F.silu(z)
        return self.out_proj(y)

    def _forward_cached(self, x, past_key_value=None, use_cache=True):
        from transformer_impl.inference.kv_cache import RecurrentStateCache
        cache = past_key_value if past_key_value is not None else RecurrentStateCache()
        B, T, _ = x.shape
        inp = self.in_proj(x)
        x_raw, z = inp.chunk(2, dim=-1)

        x_raw_t = x_raw.transpose(-1, -2)  # (B, d_inner, T)
        pad_len = self.d_conv - 1
        if "conv_state" in cache.states:
            prev_conv = cache.states["conv_state"]  # (B, d_inner, d_conv - 1)
        else:
            prev_conv = torch.zeros(B, self.d_inner, pad_len, device=x.device, dtype=x.dtype)

        if pad_len > 0:
            x_conv_in = torch.cat([prev_conv, x_raw_t], dim=-1)
            new_conv_state = x_conv_in[:, :, -pad_len:].detach() if not self.training else x_conv_in[:, :, -pad_len:]
            x_conv_out = F.conv1d(x_conv_in, self.conv1d.weight, bias=self.conv1d.bias, groups=self.d_inner)
        else:
            new_conv_state = prev_conv
            x_conv_out = self.conv1d(x_raw_t)[:, :, :T]

        x_proj = F.silu(x_conv_out.transpose(-1, -2))

        dt_x, B_proj, C_proj = self.x_proj(x_proj).split([self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_x))
        A = -torch.exp(self.A_log)
        deltaA = torch.exp(dt.unsqueeze(-1) * A)
        deltaB_u = dt.unsqueeze(-1) * B_proj.unsqueeze(2) * x_proj.unsqueeze(-1)

        h = cache.states.get(
            "ssm_state",
            torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype),
        )
        ys = []
        for t in range(T):
            h = deltaA[:, t] * h + deltaB_u[:, t]
            y = (h * C_proj[:, t].unsqueeze(1)).sum(-1) + self.D * x_proj[:, t]
            ys.append(y)
        y = torch.stack(ys, dim=1) * F.silu(z)
        out = self.out_proj(y)
        cache.update(T, conv_state=new_conv_state, ssm_state=h)
        if use_cache:
            return out, cache
        return out
