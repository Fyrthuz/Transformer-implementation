"""Offline unit tests for Knowledge Distillation (White-Box, Offline Top-K, Black-Box CoT/DPO)."""
import json
import os
import tempfile
import httpx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_impl.config import ExperimentConfig, ModelConfig, AttentionConfig, FFNConfig, PositionConfig, DatasetConfig, TrainConfig, DistillConfig
from transformer_impl.model import Transformer
from transformer_impl.datasets.base import DatasetOutput
from transformer_impl.datasets.tokenizer import train_bpe_tokenizer, HFTokenizerWrapper
from transformer_impl.losses import kd_kl_loss, sparse_topk_kd_loss, hidden_distill_loss
from transformer_impl.trainers import DistillTrainer
from transformer_impl.distillation import precompute_teacher_topk_logits, TeacherSyntheticGenerator
from transformer_impl.verifiers import get_verifier


def _tiny_cfg(d_model=64, num_layers=2, vocab_size=128, max_seq_len=32, **distill_kwargs):
    return ExperimentConfig(
        name="test_distill",
        model=ModelConfig(
            d_model=d_model,
            num_layers=num_layers,
            dropout=0.0,
            norm_type="rmsnorm",
            norm_placement="pre",
            attention=AttentionConfig(type="mha", num_heads=4),
            ffn=FFNConfig(type="swiglu", d_ff=128),
            position=PositionConfig(type="rope", max_len=64),
        ),
        dataset=DatasetConfig(name="synthetic", vocab_size=vocab_size, max_seq_len=max_seq_len),
        training=TrainConfig(batch_size=2, learning_rate=1e-3, grad_clip=1.0, tf32=False, fused_adamw=False, pin_memory=False),
        distill=DistillConfig(enabled=True, mixed_precision=None, log_interval=1, eval_steps=0, save_steps=0, max_steps=3, **distill_kwargs),
    )


@pytest.mark.parametrize("mode", ["forward_kl", "reverse_kl", "jsd"])
def test_kd_kl_loss_modes_and_gradients(mode):
    s = torch.randn(2, 6, 32, requires_grad=True)
    t = torch.randn(2, 6, 32)
    targets = torch.randint(0, 32, (2, 6))
    targets[:, :2] = -100

    loss, metrics = kd_kl_loss(s, t, targets=targets, temperature=2.0, alpha=0.5, mode=mode, return_metrics=True)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    assert 0.0 <= metrics["top1_agreement"] <= 1.0
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()


def test_kd_kl_loss_alpha_zero_matches_ce_and_zero_when_identical():
    s = torch.randn(2, 5, 20)
    t = s.clone()
    targets = torch.randint(0, 20, (2, 5))
    kd_same = kd_kl_loss(s, t, targets=targets, temperature=2.0, alpha=1.0, mode="forward_kl")
    assert kd_same.item() < 1e-5

    ce_ref = F.cross_entropy(s.reshape(-1, 20), targets.reshape(-1))
    kd_alpha0 = kd_kl_loss(s, torch.randn_like(s), targets=targets, temperature=2.0, alpha=0.0, mode="jsd")
    assert torch.isclose(kd_alpha0, ce_ref, atol=1e-5)


def test_kd_kl_loss_all_ignored_returns_zero():
    s = torch.randn(2, 4, 16, requires_grad=True)
    t = torch.randn(2, 4, 16)
    targets = torch.full((2, 4), -100, dtype=torch.long)
    loss = kd_kl_loss(s, t, targets=targets, alpha=0.5)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(s.grad).all()


@pytest.mark.parametrize("mode", ["forward_kl", "reverse_kl", "jsd"])
def test_sparse_topk_kd_loss(mode):
    s = torch.randn(2, 6, 40, requires_grad=True)
    t = torch.randn(2, 6, 40)
    t_vals, t_idx = torch.topk(t, k=8, dim=-1)
    targets = torch.randint(0, 40, (2, 6))
    targets[:, 0] = -100

    loss, metrics = sparse_topk_kd_loss(
        s, t_idx.to(torch.int32), t_vals.to(torch.float16),
        targets=targets, temperature=2.0, alpha=0.6, mode=mode, return_metrics=True,
    )
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    assert 0.0 <= metrics["top1_agreement"] <= 1.0
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()


def test_hidden_distill_loss_cosine_and_mse():
    s_h = torch.randn(2, 5, 16, requires_grad=True)
    t_h = torch.randn(2, 5, 32)
    proj = nn.Linear(16, 32, bias=False)
    mask = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]])

    l_cos = hidden_distill_loss(s_h, t_h, projector=proj, metric="cosine", mask=mask)
    l_mse = hidden_distill_loss(s_h, t_h, projector=proj, metric="mse", mask=mask)
    assert torch.isfinite(l_cos) and l_cos.item() >= 0.0
    assert torch.isfinite(l_mse) and l_mse.item() >= 0.0
    (l_cos + l_mse).backward()
    assert proj.weight.grad is not None and torch.isfinite(proj.weight.grad).all()


def test_distill_trainer_local_teacher_frozen_and_student_updates():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        t_cfg = _tiny_cfg(d_model=64, num_layers=2, vocab_size=64, max_seq_len=16)
        teacher = Transformer(t_cfg, vocab_size=64)
        t_ckpt = os.path.join(tmp, "teacher.pt")
        torch.save({"model_state_dict": teacher.state_dict()}, t_ckpt)
        teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}

        s_cfg = _tiny_cfg(
            d_model=32, num_layers=1, vocab_size=64, max_seq_len=16,
            teacher_type="local", teacher_config=None, teacher_model_path=t_ckpt,
            kd_mode="jsd", temperature=2.0, alpha=0.5, hidden_loss_coef=0.1,
        )
        t_yaml = os.path.join(tmp, "teacher.yaml")
        import yaml
        from dataclasses import asdict
        with open(t_yaml, "w") as f:
            yaml.safe_dump(asdict(t_cfg), f)
        s_cfg.distill.teacher_config = t_yaml

        student = Transformer(s_cfg, vocab_size=64)
        student_before = {k: v.clone() for k, v in student.state_dict().items()}

        items = [
            {
                "input_ids": torch.randint(1, 64, (16,)).tolist(),
                "labels": [-100] * 4 + torch.randint(1, 64, (12,)).tolist(),
            }
            for _ in range(6)
        ]
        ds = DatasetOutput(train_data=items, test_data=items[:2], vocab_size=64, pad_token_id=0, tokenizer=None)
        trainer = DistillTrainer(s_cfg, student, ds, device="cpu")
        trainer.ckpt_dir = os.path.join(tmp, "ckpts")
        os.makedirs(trainer.ckpt_dir, exist_ok=True)
        trainer.train()

        # Teacher parameters must remain strictly frozen
        for k, v in trainer.teacher_model.state_dict().items():
            assert torch.equal(v.cpu(), teacher_before[k].cpu()), f"Teacher param changed: {k}"
        # At least one student parameter must update
        changed = any(not torch.equal(v.cpu(), student_before[k].cpu()) for k, v in trainer.model.state_dict().items())
        assert changed, "Student weights did not update during distillation"
        trainer.cleanup()


def test_offline_logits_precompute_and_distill_trainer():
    torch.manual_seed(1)
    with tempfile.TemporaryDirectory() as tmp:
        t_cfg = _tiny_cfg(d_model=48, num_layers=2, vocab_size=64, max_seq_len=16)
        teacher = Transformer(t_cfg, vocab_size=64)
        raw_items = [
            {
                "input_ids": torch.randint(1, 64, (16,)).tolist(),
                "labels": [-100] * 4 + torch.randint(1, 64, (12,)).tolist(),
            }
            for _ in range(6)
        ]
        cache_path = os.path.join(tmp, "topk_cache.pt")
        payload = precompute_teacher_topk_logits(
            teacher, raw_items, pad_token_id=0, top_k=12, batch_size=2,
            device="cpu", amp_dtype=None, test_items=raw_items[:2], output_path=cache_path,
        )
        assert os.path.exists(cache_path)
        assert payload["train"][0]["teacher_topk_ids"].shape == (15, 12)
        assert payload["train"][0]["teacher_topk_ids"].dtype == torch.int32
        assert payload["train"][0]["teacher_topk_vals"].dtype == torch.float16

        s_cfg = _tiny_cfg(
            d_model=32, num_layers=1, vocab_size=64, max_seq_len=16,
            teacher_type="offline_logits", offline_logits_path=cache_path,
            kd_mode="reverse_kl", temperature=2.0, alpha=0.5,
        )
        student = Transformer(s_cfg, vocab_size=64)
        ds = DatasetOutput(train_data=[], test_data=[], vocab_size=64, pad_token_id=0, tokenizer=None)
        trainer = DistillTrainer(s_cfg, student, ds, device="cpu")
        trainer.ckpt_dir = os.path.join(tmp, "ckpts")
        os.makedirs(trainer.ckpt_dir, exist_ok=True)
        trainer.train()
        assert trainer.global_step == 3
        trainer.cleanup()


def test_teacher_synthetic_generator_mock_and_rejection_sampling():
    call_count = {"n": 0}

    def mock_handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        # First attempt wrong CVSS score, second attempt exact Log4Shell 10.0
        content = (
            "<think>Wrong draft.</think>\n\\boxed{3.1} (LOW)"
            if call_count["n"] == 1
            else "<think>AV:N AC:L PR:N UI:N S:C C:H I:H A:H gives 10.0.</think>\n\\boxed{10.0} (CRITICAL)"
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    gen = TeacherSyntheticGenerator(
        base_url="http://mock.local/v1",
        model="mock-cyber-teacher",
        transport=httpx.MockTransport(mock_handler),
    )
    verifier = get_verifier("cyber")
    seeds = [{
        "prompt": "Compute CVSS v3.1 for CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H",
        "reference": {"task_type": "cvss", "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"},
    }]
    with tempfile.TemporaryDirectory() as tmp:
        out_sft = os.path.join(tmp, "sft.jsonl")
        rows = gen.generate_sft_dataset(seeds, task="cyber_cot", verifier=verifier, min_score=0.9, samples_per_prompt=2, output_path=out_sft)
        assert len(rows) == 1
        assert rows[0]["verified_score"] == 1.0
        assert call_count["n"] == 2
        with open(out_sft) as f:
            parsed = json.loads(f.readline())
        assert "\\boxed{10.0}" in parsed["response"]

        # DPO dry-run
        out_dpo = os.path.join(tmp, "dpo.jsonl")
        dry = TeacherSyntheticGenerator(dry_run=True)
        dpo_rows = dry.generate_dpo_dataset(seeds, verifier=verifier, output_path=out_dpo)
        assert len(dpo_rows) == 1
        assert "chosen" in dpo_rows[0] and "rejected" in dpo_rows[0]


def test_hf_tokenizer_wrapper():
    with tempfile.TemporaryDirectory() as tmp:
        tok_path = os.path.join(tmp, "tok.json")
        train_bpe_tokenizer(
            ["User: CVE-2021-44228 CVSS 10.0\nAssistant: Mitigate Log4j.\n"] * 20,
            vocab_size=256,
            cache_path=tok_path,
            split_digits=True,
        )
        wrap = HFTokenizerWrapper(tok_path)
        assert wrap.vocab_size > 0
        ids = wrap.encode("CVE-2021-44228")
        assert len(ids) > 0
        decoded = wrap.decode(ids)
        assert "CVE" in decoded
        assert wrap.eos_token_id is not None
