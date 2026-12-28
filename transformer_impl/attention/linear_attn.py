import torch
from . import register_attention


def elu_feature_map(x):
    return torch.nn.functional.elu(x) + 1.0


@register_attention("linear")
class LinearAttention(torch.nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1, **kwargs):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_k = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_v = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_o = torch.nn.Linear(d_model, d_model, bias=False)
        self.dropout = torch.nn.Dropout(dropout)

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
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        q = elu_feature_map(q)
        k = elu_feature_map(k)

        new_cache = None
        if past_key_value is not None or use_cache:
            from transformer_impl.inference.kv_cache import RecurrentStateCache
            cache = past_key_value if past_key_value is not None else RecurrentStateCache()
            kv_state = cache.states.get(
                "kv_state",
                torch.zeros(B, self.num_heads, self.d_k, self.d_k, device=x.device, dtype=x.dtype),
            )
            outputs = []
            for t in range(T):
                k_t = k[:, :, t:t+1, :]
                v_t = v[:, :, t:t+1, :]
                kv_state = kv_state + (k_t.transpose(-2, -1) @ v_t)
                q_t = q[:, :, t:t+1, :]
                outputs.append(q_t @ kv_state)
            context = torch.cat(outputs, dim=2)
            cache.update(T, kv_state=kv_state)
            new_cache = cache
        elif mask is not None:
            kv_cumsum = torch.zeros(B, self.num_heads, self.d_k, self.d_k, device=x.device, dtype=x.dtype)
            outputs = []
            for t in range(T):
                k_t = k[:, :, t:t+1, :]
                v_t = v[:, :, t:t+1, :]
                kv_cumsum = kv_cumsum + (k_t.transpose(-2, -1) @ v_t)
                q_t = q[:, :, t:t+1, :]
                outputs.append(q_t @ kv_cumsum)
            context = torch.cat(outputs, dim=2)
        else:
            kv = torch.matmul(k.transpose(-2, -1), v)
            context = torch.matmul(q, kv)

        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.w_o(context)
        if use_cache:
            return out, new_cache
        return out
