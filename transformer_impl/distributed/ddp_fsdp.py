import os
from dataclasses import dataclass
import functools
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformer_impl.blocks import TransformerBlock


@dataclass
class DistributedContext:
    enabled: bool = False
    strategy: str = "none"
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    device: torch.device = torch.device("cpu")

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def init_distributed(strategy: str = "none", backend: str | None = None) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if strategy == "none" or world_size <= 1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return DistributedContext(enabled=False, strategy="none", rank=0, local_rank=0, world_size=1, device=device)

    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    return DistributedContext(
        enabled=True,
        strategy=strategy,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_ddp(model: nn.Module, ctx: DistributedContext) -> nn.Module:
    if not ctx.enabled:
        return model
    if ctx.device.type == "cuda":
        return DDP(model, device_ids=[ctx.local_rank], output_device=ctx.local_rank, find_unused_parameters=True)
    return DDP(model, find_unused_parameters=True)


def wrap_model_fsdp(model: nn.Module, ctx: DistributedContext, mixed_precision: str | None = None) -> nn.Module:
    """Wrap model with PyTorch FSDP (FullyShardedDataParallel) using TransformerBlock auto-wrap policy."""
    if not ctx.enabled:
        return model
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy

    mp_policy = None
    if mixed_precision == "bf16" and ctx.device.type == "cuda":
        mp_policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
    elif mixed_precision == "fp16" and ctx.device.type == "cuda":
        mp_policy = MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float16, buffer_dtype=torch.float16)

    auto_wrap = ModuleWrapPolicy({TransformerBlock})
    device_id = ctx.local_rank if ctx.device.type == "cuda" else None
    return FSDP(model, auto_wrap_policy=auto_wrap, mixed_precision=mp_policy, device_id=device_id)


def reduce_mean(value: torch.Tensor, ctx: DistributedContext) -> torch.Tensor:
    if not ctx.enabled or not dist.is_initialized():
        return value
    t = value.detach().clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= ctx.world_size
    return t
