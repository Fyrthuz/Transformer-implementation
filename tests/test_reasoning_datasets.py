"""Tests for expanded 33-dataset catalog, reasoning_synth, atomic <think> tokens,
Looped Hybrid Core (Mamba-2 + MLA + DeepSeekMoE + ACT), ReasoningGenerator, and
SFT/GRPO reasoning TensorBoard logging.
"""
import os
import shutil
import tempfile
import pytest
import torch

from transformer_impl.config import config_from_yaml
from transformer_impl.datasets import DATASET_REGISTRY, DATASET_CATEGORIES, get_dataset_preparer
from transformer_impl.model import Transformer
from transformer_impl.inference import ReasoningGenerator, parse_reasoning_output
from transformer_impl.verifiers import MathVerifier, FormatVerifier
from transformer_impl.trainers import SFTTrainer, GRPOTrainer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_expanded_dataset_registry_count_and_categories():
    assert len(DATASET_REGISTRY) >= 33, f"Expected >= 33 datasets, got {len(DATASET_REGISTRY)}"
    for cat in ("Pre-training", "SFT / Chat / Code", "Reasoning / CoT", "Alignment / Preference"):
        assert cat in DATASET_CATEGORIES
        for name in DATASET_CATEGORIES[cat]:
            assert name in DATASET_REGISTRY, f"Missing dataset in registry: {name}"


def test_reasoning_synth_and_atomic_think_tokens():
    with tempfile.TemporaryDirectory() as tmp:
        ds = get_dataset_preparer("reasoning_synth")().prepare({
            "max_train_chunks": 60,
            "max_test_chunks": 15,
            "max_seq_len": 160,
            "vocab_size": 512,
            "cache_dir": tmp,
            "seed": 123,
        })
        assert len(ds.train_data) >= 50
        assert len(ds.test_data) >= 10
        tok = ds.tokenizer
        assert tok.think_start_id is not None
        assert tok.think_end_id is not None
        assert tok.eos_token_id is not None
        # Atomic single-token encoding for <think> and </think>
        assert tok.encode("<think>") == [tok.think_start_id]
        assert tok.encode("</think>") == [tok.think_end_id]

        # Train and test questions must be strictly disjoint
        train_qs = {x["question"] for x in ds.train_data}
        test_qs = {x["question"] for x in ds.test_data}
        assert len(train_qs & test_qs) == 0

        # Ground-truth reasoning traces must pass MathVerifier and FormatVerifier 100%
        mv = MathVerifier()
        fv = FormatVerifier()
        for item in ds.train_data[:20]:
            assert mv.verify(item["answer"], item["answer_num"]) == 1.0
            assert fv.verify(item["answer"]) == 1.0
            # Prompt tokens must be masked with -100 in labels
            p_len = len(item["prompt_ids"])
            assert all(l == -100 for l in item["labels"][:p_len])


def test_looped_hybrid_mla_mamba2_deepseek_moe():
    cfg = config_from_yaml("configs/looped_hybrid_mla_mamba2_reasoning.yaml")
    cfg.model.d_model = 64
    cfg.model.ffn.d_ff = 128
    for entry in cfg.model.layer_pattern:
        if "attention" in entry:
            if entry["attention"].get("type") == "mamba2":
                entry["attention"]["headdim"] = 16
                entry["attention"]["chunk_size"] = 8
            elif entry["attention"].get("type") == "mla":
                entry["attention"]["kv_lora_rank"] = 16
                entry["attention"]["q_lora_rank"] = 24
                entry["attention"]["qk_rope_head_dim"] = 8
        if "ffn" in entry and "d_ff" in entry["ffn"]:
            entry["ffn"]["d_ff"] = 128

    model = Transformer(cfg, vocab_size=128).to(DEVICE)
    assert model.prelude_layers[0].attn_type == "mamba2"
    assert model.looped_core.core_layers[0].attn_type == "mamba2"
    assert model.looped_core.core_layers[1].attn_type == "mla"
    assert model.coda_layers[0].attn_type == "mla"

    x = torch.randint(0, 128, (2, 16), device=DEVICE)
    mask = model.generate_causal_mask(16, DEVICE)
    logits = model(x, mask=mask)
    assert logits.shape == (2, 16, 128)
    loss = logits.mean() + 0.01 * sum(model.auxiliary_losses())
    loss.backward()
    model.update_moe_biases()

    ls = model.get_looped_stats()
    assert "AvgSteps" in ls and "PonderLoss" in ls
    assert "load_cv" in model.get_moe_stats()

    # Cached generation works seamlessly through hybrid looped core
    model.eval()
    prompt = torch.randint(0, 128, (1, 6), device=DEVICE)
    gen = model.generate(prompt, max_new_tokens=5, temperature=0.0, device=DEVICE, use_cache=True)
    assert gen.shape == (1, 11)


def test_reasoning_generator_budget_forcing_and_best_of_n():
    with tempfile.TemporaryDirectory() as tmp:
        ds = get_dataset_preparer("reasoning_synth")().prepare({
            "max_train_chunks": 20, "max_test_chunks": 5, "max_seq_len": 128,
            "vocab_size": 256, "cache_dir": tmp, "seed": 7,
        })
        cfg = config_from_yaml("configs/looped_hybrid_mla_mamba2_reasoning.yaml")
        cfg.model.d_model = 64
        for entry in cfg.model.layer_pattern:
            if "attention" in entry:
                if entry["attention"].get("type") == "mamba2":
                    entry["attention"]["headdim"] = 16
                    entry["attention"]["chunk_size"] = 8
                elif entry["attention"].get("type") == "mla":
                    entry["attention"]["kv_lora_rank"] = 16
                    entry["attention"]["q_lora_rank"] = 24
                    entry["attention"]["qk_rope_head_dim"] = 8
            if "ffn" in entry and "d_ff" in entry["ffn"]:
                entry["ffn"]["d_ff"] = 128
        model = Transformer(cfg, vocab_size=ds.vocab_size).to(DEVICE).eval()
        rg = ReasoningGenerator(model, ds.tokenizer, device=DEVICE)

        r1 = rg.generate_with_budget_forcing(
            "Question: 2 + 2 = ?\nAnswer:\n",
            min_think_tokens=4, max_think_tokens=12, max_answer_tokens=6,
            temperature=0.0, num_loops=2,
        )
        assert r1.total_tokens > 0
        assert r1.num_loops == 2

        r_best = rg.generate_best_of_n(
            "Question: 2 + 2 = ?\nAnswer:\n",
            n=3, strategy="majority_vote", temperature=0.8, max_think_tokens=8, max_answer_tokens=4,
        )
        assert isinstance(r_best.votes, dict)

        t, a = parse_reasoning_output("<think>\nstep 1\n</think>\n\\boxed{42}")
        assert "step 1" in t and "42" in a


def test_sft_and_grpo_log_reasoning_tensorboard_scalars():
    with tempfile.TemporaryDirectory() as tmp:
        ds = get_dataset_preparer("reasoning_synth")().prepare({
            "max_train_chunks": 16, "max_test_chunks": 4, "max_seq_len": 128,
            "vocab_size": 256, "cache_dir": tmp, "seed": 9,
        })
        cfg = config_from_yaml("configs/looped_hybrid_mla_mamba2_reasoning.yaml")
        cfg.name = "_tmp_test_reasoning_sft"
        cfg.model.d_model = 64
        cfg.training.batch_size = 4
        cfg.sft.max_steps = 2
        cfg.sft.eval_steps = 2
        cfg.sft.save_steps = 0
        cfg.sft.log_interval = 1
        cfg.sft.mixed_precision = None
        for entry in cfg.model.layer_pattern:
            if "attention" in entry:
                if entry["attention"].get("type") == "mamba2":
                    entry["attention"]["headdim"] = 16
                    entry["attention"]["chunk_size"] = 8
                elif entry["attention"].get("type") == "mla":
                    entry["attention"]["kv_lora_rank"] = 16
                    entry["attention"]["q_lora_rank"] = 24
                    entry["attention"]["qk_rope_head_dim"] = 8
            if "ffn" in entry and "d_ff" in entry["ffn"]:
                entry["ffn"]["d_ff"] = 128

        model = Transformer(cfg, vocab_size=ds.vocab_size).to(DEVICE)
        sft = SFTTrainer(cfg, model, ds, DEVICE)
        sft.train()

        cfg_g = config_from_yaml("configs/looped_hybrid_mla_mamba2_grpo.yaml")
        cfg_g.name = "_tmp_test_reasoning_grpo"
        cfg_g.model.d_model = 64
        cfg_g.training.batch_size = 2
        cfg_g.grpo.group_size = 2
        cfg_g.grpo.max_steps = 2
        cfg_g.grpo.eval_steps = 2
        cfg_g.grpo.save_steps = 0
        cfg_g.grpo.max_gen_length = 8
        cfg_g.grpo.eval_reasoning_samples = 2
        cfg_g.grpo.log_interval = 1
        cfg_g.grpo.mixed_precision = None
        cfg_g.model.layer_pattern = cfg.model.layer_pattern

        grpo = GRPOTrainer(cfg_g, model, ds, DEVICE)
        grpo.train()

        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea_sft = EventAccumulator(f"runs/{cfg.name}")
        ea_sft.Reload()
        sft_tags = set(ea_sft.Tags().get("scalars", []))
        assert "Looped/AvgSteps" in sft_tags
        assert "MoE/load_cv" in sft_tags
        assert "Eval/ReasoningPassAt1" in sft_tags

        ea_grpo = EventAccumulator(f"runs/{cfg_g.name}")
        ea_grpo.Reload()
        grpo_tags = set(ea_grpo.Tags().get("scalars", []))
        assert "GRPO/MeanReward" in grpo_tags
        assert "Eval/GRPO_PassRate" in grpo_tags


def test_chatbot_reasoning_dataset_and_200m_config():
    assert "chatbot_reasoning" in DATASET_REGISTRY
    with tempfile.TemporaryDirectory() as tmp:
        ds = get_dataset_preparer("chatbot_reasoning")().prepare({
            "max_train_chunks": 30, "max_test_chunks": 10, "max_seq_len": 256,
            "vocab_size": 512, "cache_dir": tmp, "offline_only": True, "seed": 42,
        })
        assert len(ds.train_data) > 0
        assert len(ds.test_data) > 0
        assert ds.train_data[0]["question"].startswith("User: ")
        assert "Assistant:\n" in ds.train_data[0]["question"]

    cfg = config_from_yaml("configs/chatbot_reasoning_200m_mhc_sft.yaml")
    model = Transformer(cfg, vocab_size=16000)
    n_params = sum(p.numel() for p in model.parameters())
    assert 195_000_000 <= n_params <= 215_000_000, f"Expected ~200M params, got {n_params:,}"
    assert model.residual_type == "mhc"
    assert model.architecture == "looped"


def test_scaling_budget_calculator_and_packing():
    from transformer_impl.utils.scaling import analyze_model_params, compute_training_budget
    with tempfile.TemporaryDirectory() as tmp:
        ds = get_dataset_preparer("chatbot_reasoning")().prepare({
            "max_train_chunks": 60, "max_test_chunks": 10, "max_seq_len": 256,
            "vocab_size": 512, "cache_dir": tmp, "offline_only": True, "packing": True, "seed": 42,
        })
        assert len(ds.train_data) > 0
        real_toks = sum(sum(x["attention_mask"]) for x in ds.train_data)
        total_toks = len(ds.train_data) * 256
        density = real_toks / max(total_toks, 1)
        assert density > 0.70, f"Expected packed density > 0.70, got {density:.2f}"

        cfg = config_from_yaml("configs/looped_hybrid_mla_mamba2_reasoning.yaml")
        cfg.model.d_model = 64
        for entry in cfg.model.layer_pattern:
            if "attention" in entry:
                if entry["attention"].get("type") == "mamba2":
                    entry["attention"]["headdim"] = 16
                    entry["attention"]["chunk_size"] = 8
                elif entry["attention"].get("type") == "mla":
                    entry["attention"]["kv_lora_rank"] = 16
                    entry["attention"]["q_lora_rank"] = 24
                    entry["attention"]["qk_rope_head_dim"] = 8
            if "ffn" in entry and "d_ff" in entry["ffn"]:
                entry["ffn"]["d_ff"] = 128
        m = Transformer(cfg, vocab_size=ds.vocab_size)
        pinfo = analyze_model_params(m)
        assert pinfo["active_params"] <= pinfo["total_params"]
        assert pinfo["compute_equiv_params"] >= pinfo["active_params"]

        b_ep = compute_training_budget(m, ds, batch_size=4, accum_steps=1, max_seq_len=256, target_epochs=6.0)
        assert b_ep["effective_epochs"] == pytest.approx(6.0, abs=0.5)
        assert any("Data-constrained" in w for w in b_ep["warnings"])

        b_ch = compute_training_budget(m, ds, batch_size=4, accum_steps=1, max_seq_len=256, tokens_per_param=20.0)
        assert b_ch["target_tokens"] == int(round(pinfo["active_params"] * 20.0))


def test_chatgpt_diverse_datasets_share_tokenizer():
    assert "pretrain_diverse" in DATASET_REGISTRY
    assert "chatbot_diverse" in DATASET_REGISTRY
    assert len(DATASET_REGISTRY) >= 36

    with tempfile.TemporaryDirectory() as tmp:
        pre = get_dataset_preparer("pretrain_diverse")().prepare({
            "max_train_chunks": 24,
            "max_test_chunks": 6,
            "max_seq_len": 128,
            "vocab_size": 512,
            "cache_dir": tmp,
            "offline_only": True,
            "seed": 42,
        })
        assert len(pre.train_data) == 24
        assert len(pre.test_data) == 6
        assert len(pre.train_data[0]["input_ids"]) == 128
        tok_path = os.path.join(tmp, "chatgpt_diverse_v512_bpe.json")
        assert os.path.exists(tok_path)

        chat_packed = get_dataset_preparer("chatbot_diverse")().prepare({
            "max_train_chunks": 30,
            "max_test_chunks": 10,
            "max_seq_len": 256,
            "vocab_size": 512,
            "cache_dir": tmp,
            "offline_only": True,
            "packing": True,
            "seed": 42,
        })
        chat_unpacked = get_dataset_preparer("chatbot_diverse")().prepare({
            "max_train_chunks": 30,
            "max_test_chunks": 10,
            "max_seq_len": 256,
            "vocab_size": 512,
            "cache_dir": tmp,
            "offline_only": True,
            "packing": False,
            "seed": 42,
        })
        # Exact same shared tokenizer vocab & special token IDs across all 3 stages
        assert pre.vocab_size == chat_packed.vocab_size == chat_unpacked.vocab_size
        assert pre.tokenizer.think_start_id == chat_packed.tokenizer.think_start_id
        assert pre.tokenizer.eos_token_id == chat_unpacked.tokenizer.eos_token_id
        assert len(chat_packed.train_data) > 0
        assert len(chat_unpacked.train_data) > 0
        assert chat_unpacked.train_data[0]["question"].startswith("User: ")
        assert "Assistant:\n" in chat_unpacked.train_data[0]["question"]


def test_bilingual_chatgpt_suite_digit_bpe_and_process_math():
    from transformer_impl.verifiers import ProcessMathVerifier
    assert len(DATASET_REGISTRY) >= 39
    for name in ("pretrain_chatgpt_bilingual", "sft_chatgpt_bilingual", "dpo_chatgpt_bilingual"):
        assert name in DATASET_REGISTRY

    with tempfile.TemporaryDirectory() as tmp:
        pre = get_dataset_preparer("pretrain_chatgpt_bilingual")().prepare({
            "max_train_chunks": 20, "max_test_chunks": 5, "max_seq_len": 128,
            "vocab_size": 512, "cache_dir": tmp, "offline_only": True, "seed": 42,
        })
        sft_p = get_dataset_preparer("sft_chatgpt_bilingual")().prepare({
            "max_train_chunks": 40, "max_test_chunks": 10, "max_seq_len": 256,
            "vocab_size": 512, "cache_dir": tmp, "offline_only": True, "packing": True, "seed": 42,
        })
        sft_u = get_dataset_preparer("sft_chatgpt_bilingual")().prepare({
            "max_train_chunks": 40, "max_test_chunks": 10, "max_seq_len": 256,
            "vocab_size": 512, "cache_dir": tmp, "offline_only": True, "packing": False, "seed": 42,
        })
        dpo = get_dataset_preparer("dpo_chatgpt_bilingual")().prepare({
            "max_train_chunks": 10, "max_test_chunks": 4, "max_seq_len": 256,
            "vocab_size": 512, "cache_dir": tmp, "offline_only": True, "seed": 42,
        })
        # Exact shared vocab & special tokens across all 4 stages
        assert pre.vocab_size == sft_p.vocab_size == sft_u.vocab_size == dpo.vocab_size
        assert pre.tokenizer.think_start_id == sft_u.tokenizer.think_start_id == dpo.tokenizer.think_start_id
        # Digit-splitting: multi-digit number "14" encodes to 2 separate tokens
        d_ids = pre.tokenizer.encode("14")
        assert len(d_ids) == 2, f"Expected single-digit split for '14', got {d_ids}"
        assert "Bogotá" in pre.tokenizer.decode(pre.tokenizer.encode("Bogotá"))
        assert len(sft_p.train_data) > 0 and len(sft_u.train_data) > 0 and len(dpo.train_data) > 0

    pv = ProcessMathVerifier()
    # Both steps and final answer correct -> 1.0
    assert pv.verify(
        "<think>\nStep 1: 14 + 6 = <<14+6=20>>20.\nStep 2: 20 * 3 = <<20*3=60>>60.\n</think>\n\\boxed{60}",
        "60",
    ) == pytest.approx(1.0)
    # 1 of 2 steps correct, wrong final answer -> partial dense reward = 0.45 * 0.5 = 0.225
    assert pv.verify(
        "<think>\nStep 1: 14 + 6 = <<14+6=20>>20.\nStep 2: 20 * 3 = <<20*3=50>>50.\n</think>\n\\boxed{50}",
        "60",
    ) == pytest.approx(0.225)
    # All wrong -> 0.0
    assert pv.verify(
        "<think>\nStep 1: 7 * 8 = 48.\n</think>\n\\boxed{48}",
        "56",
    ) == pytest.approx(0.0)


def test_dpo_trainer_detached_ref_and_pad_mask():
    from transformer_impl.trainers import DPOTrainer
    with tempfile.TemporaryDirectory() as tmp:
        dpo_ds = get_dataset_preparer("dpo_chatgpt_bilingual")().prepare({
            "max_train_chunks": 6, "max_test_chunks": 2, "max_seq_len": 64,
            "vocab_size": 256, "cache_dir": tmp, "offline_only": True, "seed": 7,
        })
        cfg = config_from_yaml("configs/looped_hybrid_mla_mamba2_reasoning.yaml")
        cfg.name = "_tmp_test_dpo_bilingual"
        cfg.model.d_model = 64
        cfg.training.batch_size = 2
        cfg.dpo.enabled = True
        cfg.dpo.beta = 0.1
        cfg.dpo.max_steps = 2
        cfg.dpo.eval_steps = 2
        cfg.dpo.save_steps = 0
        cfg.dpo.log_interval = 1
        cfg.dpo.mixed_precision = None
        cfg.sft.enabled = False
        for entry in cfg.model.layer_pattern:
            if "attention" in entry:
                if entry["attention"].get("type") == "mamba2":
                    entry["attention"]["headdim"] = 16
                    entry["attention"]["chunk_size"] = 8
                elif entry["attention"].get("type") == "mla":
                    entry["attention"]["kv_lora_rank"] = 16
                    entry["attention"]["q_lora_rank"] = 24
                    entry["attention"]["qk_rope_head_dim"] = 8
            if "ffn" in entry and "d_ff" in entry["ffn"]:
                entry["ffn"]["d_ff"] = 128

        m = Transformer(cfg, vocab_size=dpo_ds.vocab_size).to(DEVICE)
        # Touch forward first to verify detached ref_model survives non-leaf attrs
        x = torch.randint(0, dpo_ds.vocab_size, (2, 8), device=DEVICE)
        _ = m(x, mask=m.generate_causal_mask(8, DEVICE))
        trainer = DPOTrainer(cfg, m, dpo_ds, DEVICE)
        trainer.train()
        assert "Accuracy" in trainer._last_dpo_stats
        assert "RewardMargin" in trainer._last_dpo_stats


