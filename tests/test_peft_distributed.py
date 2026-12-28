"""Tests for Phase 5: PEFT (LoRA, DoRA, QLoRA NF4) and Distributed (DDP, FSDP, TP, PP GPipe & 1F1B)."""
import os
import socket
import tempfile
import pytest
import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.distributed as dist

from transformer_impl.config import config_from_dict, PEFTConfig
from transformer_impl.model import Transformer
from transformer_impl.peft import (
    LoRALinear,
    DoRALinear,
    QLoRALinear,
    apply_peft,
    count_trainable_parameters,
    merge_peft,
    unmerge_peft,
    save_peft_adapter,
    load_peft_adapter,
)
from transformer_impl.distributed import (
    ColumnParallelLinear,
    RowParallelLinear,
    parallelize_model_tp,
    partition_model_into_stages,
    run_gpipe_schedule,
    run_1f1b_schedule,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_model(num_layers=4, attn_type="mha", ffn_type="swiglu"):
    cfg = config_from_dict({
        "name": "test_peft_dist",
        "model": {
            "d_model": 64,
            "num_layers": num_layers,
            "dropout": 0.0,
            "attention": {"type": attn_type, "num_heads": 4, "kv_lora_rank": 16, "qk_rope_head_dim": 8},
            "ffn": {"type": ffn_type, "d_ff": 128},
            "position": {"type": "rope", "max_len": 128},
        },
    })
    return Transformer(cfg, vocab_size=64)


# ---------------------------------------------------------------------------
# PEFT: LoRA, DoRA, QLoRA (NF4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["lora", "dora", "qlora"])
def test_peft_trainable_and_backward(method):
    torch.manual_seed(0)
    model = _make_model(num_layers=2, attn_type="mla")
    peft_cfg = PEFTConfig(enabled=True, method=method, r=4, alpha=8.0, dropout=0.0)
    apply_peft(model, peft_cfg)

    trainable, total = count_trainable_parameters(model)
    assert 0 < trainable < total
    if method == "lora":
        assert any(isinstance(m, LoRALinear) for m in model.modules())
    elif method == "dora":
        assert any(isinstance(m, DoRALinear) for m in model.modules())
    else:
        assert any(isinstance(m, QLoRALinear) for m in model.modules())

    x = torch.randint(0, 64, (2, 12))
    mask = model.generate_causal_mask(12, "cpu")
    logits = model(x, mask=mask)
    logits.mean().backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert not torch.isnan(p.grad).any()
        else:
            assert p.grad is None


@pytest.mark.parametrize("method", ["lora", "dora"])
def test_peft_merge_unmerge_exact(method):
    torch.manual_seed(1)
    model = _make_model(num_layers=2).eval()
    peft_cfg = PEFTConfig(enabled=True, method=method, r=4, alpha=8.0, dropout=0.0)
    apply_peft(model, peft_cfg)
    # Perturb lora_B so delta != 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.05)

    x = torch.randint(0, 64, (2, 10))
    mask = model.generate_causal_mask(10, "cpu")
    y_unmerged = model(x, mask=mask)
    merge_peft(model)
    y_merged = model(x, mask=mask)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-5)

    unmerge_peft(model)
    y_after_unmerge = model(x, mask=mask)
    assert torch.allclose(y_unmerged, y_after_unmerge, atol=1e-5)


def test_peft_save_load_adapter():
    model1 = _make_model(num_layers=2)
    peft_cfg = PEFTConfig(enabled=True, method="lora", r=4, alpha=8.0, dropout=0.0)
    apply_peft(model1, peft_cfg)
    with torch.no_grad():
        for name, p in model1.named_parameters():
            if "lora_B" in name:
                p.fill_(0.123)

    model2 = _make_model(num_layers=2)
    apply_peft(model2, peft_cfg)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "adapter.pt")
        save_peft_adapter(model1, path)
        res = load_peft_adapter(model2, path)
        assert res["loaded"] > 0
        for (n1, p1), (n2, p2) in zip(model1.named_parameters(), model2.named_parameters()):
            if "lora_B" in n1:
                assert torch.allclose(p1, p2)


# ---------------------------------------------------------------------------
# Tensor Parallelism (2 ranks, gloo)
# ---------------------------------------------------------------------------

def _tp_worker(rank, world_size, port, state_dict, x_data, out_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        model = _make_model(num_layers=2, attn_type="mha", ffn_type="swiglu").eval()
        model.load_state_dict(state_dict)
        parallelize_model_tp(model)
        mask = model.generate_causal_mask(x_data.size(1), "cpu")
        with torch.no_grad():
            y = model(x_data, mask=mask)
        if rank == 0:
            out_queue.put(y.cpu().numpy())
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_2_ranks_exact():
    torch.manual_seed(42)
    dense = _make_model(num_layers=2, attn_type="mha", ffn_type="swiglu").eval()
    x = torch.randint(0, 64, (2, 10))
    mask = dense.generate_causal_mask(10, "cpu")
    with torch.no_grad():
        y_ref = dense(x, mask=mask)

    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    sd = {k: v.clone() for k, v in dense.state_dict().items()}
    mp.spawn(_tp_worker, args=(2, port, sd, x.clone(), q), nprocs=2, join=True)
    y_tp = torch.from_numpy(q.get())
    assert torch.allclose(y_ref, y_tp, atol=1e-5), f"TP max diff: {(y_ref - y_tp).abs().max().item()}"


# ---------------------------------------------------------------------------
# Pipeline Parallelism: GPipe and 1F1B equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
def test_pipeline_parallel_schedule_exact(schedule):
    torch.manual_seed(9)
    ref_model = _make_model(num_layers=4, attn_type="mha", ffn_type="swiglu").train()
    pp_model = _make_model(num_layers=4, attn_type="mha", ffn_type="swiglu").train()
    pp_model.load_state_dict(ref_model.state_dict())

    x = torch.randint(0, 64, (4, 10))
    y = torch.randint(0, 64, (4, 10))
    mask = ref_model.generate_causal_mask(10, "cpu")
    loss_fn = nn.CrossEntropyLoss()

    # Reference full forward+backward
    ref_logits = ref_model(x, mask=mask)
    ref_loss = loss_fn(ref_logits.reshape(-1, 64), y.reshape(-1))
    ref_loss.backward()

    # Pipeline parallel across 2 stages and 2 microbatches
    stages = partition_model_into_stages(pp_model, num_stages=2)
    mb_x = list(x.chunk(2, dim=0))
    mb_y = list(y.chunk(2, dim=0))
    if schedule == "gpipe":
        pp_loss = run_gpipe_schedule(stages, mb_x, mb_y, loss_fn, mask=mask, rotary_emb=pp_model.rotary_emb)
    else:
        pp_loss = run_1f1b_schedule(stages, mb_x, mb_y, loss_fn, mask=mask, rotary_emb=pp_model.rotary_emb)

    assert abs(ref_loss.item() - pp_loss) < 1e-5
    for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), pp_model.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch at {n1}"


# ---------------------------------------------------------------------------
# DDP smoke test (2 ranks, gloo)
# ---------------------------------------------------------------------------

def _ddp_worker(rank, world_size, port, ok_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = _make_model(num_layers=2)
        ddp_model = DDP(model)
        x = torch.randint(0, 64, (2, 8))
        loss = ddp_model(x).mean()
        loss.backward()
        if rank == 0:
            ok_queue.put(True)
    finally:
        dist.destroy_process_group()


def test_ddp_2_ranks_smoke():
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_ddp_worker, args=(2, port, q), nprocs=2, join=True)
    assert q.get() is True
