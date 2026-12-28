import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


def _get_tp_world_size_rank(group=None) -> tuple[int, int]:
    if dist.is_initialized():
        return dist.get_world_size(group=group), dist.get_rank(group=group)
    return 1, 0


class _CopyToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad_output):
        if dist.is_initialized():
            grad = grad_output.contiguous()
            dist.all_reduce(grad, group=ctx.group)
            return grad, None
        return grad_output, None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        if dist.is_initialized():
            out = x.contiguous()
            dist.all_reduce(out, group=group)
            return out
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class _GatherFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        world_size, _ = _get_tp_world_size_rank(group)
        if world_size == 1:
            return x
        tensors = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(tensors, x.contiguous(), group=group)
        return torch.cat(tensors, dim=-1)

    @staticmethod
    def backward(ctx, grad_output):
        world_size, rank = _get_tp_world_size_rank(ctx.group)
        if world_size == 1:
            return grad_output, None
        chunks = torch.chunk(grad_output, world_size, dim=-1)
        return chunks[rank].contiguous(), None


class ColumnParallelLinear(nn.Module):
    """Megatron-LM Column-Parallel Linear: shards output features across TP ranks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gather_output: bool = False,
        group=None,
    ):
        super().__init__()
        self.group = group
        self.world_size, self.rank = _get_tp_world_size_rank(group)
        assert out_features % self.world_size == 0, (
            f"out_features ({out_features}) must be divisible by tp_size ({self.world_size})"
        )
        self.in_features = in_features
        self.out_features = out_features
        self.out_per_rank = out_features // self.world_size
        self.gather_output = gather_output

        self.weight = nn.Parameter(torch.empty(self.out_per_rank, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_per_rank))
        else:
            self.register_parameter("bias", None)
        nn.init.xavier_uniform_(self.weight)

    @staticmethod
    def from_linear(linear: nn.Linear, gather_output: bool = False, group=None) -> "ColumnParallelLinear":
        layer = ColumnParallelLinear(
            linear.in_features, linear.out_features,
            bias=linear.bias is not None, gather_output=gather_output, group=group,
        ).to(linear.weight.device)
        start = layer.rank * layer.out_per_rank
        end = start + layer.out_per_rank
        with torch.no_grad():
            layer.weight.copy_(linear.weight.data[start:end])
            if linear.bias is not None:
                layer.bias.copy_(linear.bias.data[start:end])
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_parallel = _CopyToModelParallelRegion.apply(x, self.group)
        out = F.linear(x_parallel, self.weight, self.bias)
        if self.gather_output:
            out = _GatherFromModelParallelRegion.apply(out, self.group)
        return out


class RowParallelLinear(nn.Module):
    """Megatron-LM Row-Parallel Linear: shards input features across TP ranks + AllReduce."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        group=None,
    ):
        super().__init__()
        self.group = group
        self.world_size, self.rank = _get_tp_world_size_rank(group)
        assert in_features % self.world_size == 0, (
            f"in_features ({in_features}) must be divisible by tp_size ({self.world_size})"
        )
        self.in_features = in_features
        self.out_features = out_features
        self.in_per_rank = in_features // self.world_size
        self.input_is_parallel = input_is_parallel

        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_rank))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.xavier_uniform_(self.weight)

    @staticmethod
    def from_linear(linear: nn.Linear, input_is_parallel: bool = True, group=None) -> "RowParallelLinear":
        layer = RowParallelLinear(
            linear.in_features, linear.out_features,
            bias=linear.bias is not None, input_is_parallel=input_is_parallel, group=group,
        ).to(linear.weight.device)
        start = layer.rank * layer.in_per_rank
        end = start + layer.in_per_rank
        with torch.no_grad():
            layer.weight.copy_(linear.weight.data[:, start:end])
            if linear.bias is not None:
                layer.bias.copy_(linear.bias.data)
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.input_is_parallel:
            chunks = torch.chunk(x, self.world_size, dim=-1)
            x = chunks[self.rank].contiguous()
        out_partial = F.linear(x, self.weight)
        out = _ReduceFromModelParallelRegion.apply(out_partial, self.group)
        if self.bias is not None:
            out = out + self.bias
        return out


def parallelize_model_tp(model: nn.Module, group=None) -> nn.Module:
    """Shard standard Transformer attention (Q/K/V col, O row) and FFN (w1/w3 col, w2 row) across TP ranks."""
    world_size, _ = _get_tp_world_size_rank(group)
    if world_size <= 1:
        return model

    for layer in getattr(model, "layers", []):
        attn = layer.attention
        if hasattr(attn, "w_q") and hasattr(attn, "w_k") and hasattr(attn, "w_v") and hasattr(attn, "w_o"):
            if attn.num_heads % world_size == 0:
                kv_h = getattr(attn, "num_kv_heads", attn.num_heads)
                if kv_h % world_size == 0:
                    attn.w_q = ColumnParallelLinear.from_linear(attn.w_q, gather_output=False, group=group)
                    attn.w_k = ColumnParallelLinear.from_linear(attn.w_k, gather_output=False, group=group)
                    attn.w_v = ColumnParallelLinear.from_linear(attn.w_v, gather_output=False, group=group)
                    attn.w_o = RowParallelLinear.from_linear(attn.w_o, input_is_parallel=True, group=group)
                    attn.num_heads = attn.num_heads // world_size
                    if hasattr(attn, "num_kv_heads"):
                        attn.num_kv_heads = kv_h // world_size
                    attn.d_model = attn.num_heads * attn.d_k

        ffn = layer.ffn
        if hasattr(ffn, "w1") and hasattr(ffn, "w2") and hasattr(ffn, "w3"):
            if ffn.w1.out_features % world_size == 0:
                ffn.w1 = ColumnParallelLinear.from_linear(ffn.w1, gather_output=False, group=group)
                ffn.w3 = ColumnParallelLinear.from_linear(ffn.w3, gather_output=False, group=group)
                ffn.w2 = RowParallelLinear.from_linear(ffn.w2, input_is_parallel=True, group=group)
    return model
