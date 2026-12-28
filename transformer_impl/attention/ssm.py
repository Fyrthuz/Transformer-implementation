import torch
import torch.nn.functional as F
from . import register_attention


@register_attention("ssm")
class SSMBlock(torch.nn.Module):
    def __init__(self, d_model, d_state=16, dropout=0.1, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dropout = torch.nn.Dropout(dropout)

        self.in_proj = torch.nn.Linear(d_model, d_model * 2)
        self.out_proj = torch.nn.Linear(d_model, d_model)

        A = torch.arange(1, d_state + 1, dtype=torch.float).unsqueeze(0).repeat(d_model, 1)
        self.A_log = torch.nn.Parameter(torch.log(A))
        self.B = torch.nn.Parameter(torch.randn(d_model, d_state) * 0.01)
        self.C = torch.nn.Parameter(torch.randn(d_model, d_state) * 0.01)
        self.D = torch.nn.Parameter(torch.ones(d_model))
        self.dt = torch.nn.Parameter(torch.log(torch.ones(d_model) * 0.001))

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
            return self._forward_impl(x, mask=mask, past_key_value=past_key_value, use_cache=use_cache)
        if self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, mask,
                use_reentrant=False, preserve_rng_state=False,
            )
        return self._forward_impl(x, mask)

    def _forward_impl(self, x, mask=None, past_key_value=None, use_cache=False):
        B, T, D = x.shape
        inp = self.in_proj(x)
        x_proj, z = inp.chunk(2, dim=-1)
        x_proj = F.silu(x_proj)

        dt = F.softplus(self.dt).view(1, 1, D)
        A = -torch.exp(self.A_log)

        deltaA = torch.exp(dt.unsqueeze(-1) * A)  # (1, 1, D, d_state)
        deltaB_u = dt.unsqueeze(-1) * self.B * x_proj.unsqueeze(-1)

        cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import RecurrentStateCache
            cache = past_key_value if past_key_value is not None else RecurrentStateCache()
            h = cache.states.get("ssm_state", torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype))
        else:
            h = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)

        ys = []
        dA = deltaA.squeeze(0).squeeze(0)  # (D, d_state)
        for t in range(T):
            h = dA * h + deltaB_u[:, t]
            y = (h * self.C).sum(-1) + self.D * x_proj[:, t]
            ys.append(y)
        y = torch.stack(ys, dim=1) * F.silu(z)
        out = self.out_proj(y)
        if cache is not None:
            cache.update(T, ssm_state=h)
        if use_cache:
            return out, cache
        return out
