"""Tests for Phase 6: RewardModel, Bradley-Terry loss, PPO with real RM + GAE,
Verifiers (Math, Code with timeout, Format, Composite), GRPO true group_size,
and BenchmarkEvaluator + lm-eval adapter.
"""
import os
import tempfile
import pytest
import torch

from transformer_impl.config import config_from_dict
from transformer_impl.model import Transformer
from transformer_impl.reward_model import RewardModel
from transformer_impl.losses import bradley_terry_loss
from transformer_impl.trainers import RewardModelTrainer, PPOTrainer, GRPOTrainer
from transformer_impl.datasets.base import DatasetOutput
from transformer_impl.verifiers import get_verifier, MathVerifier, CodeVerifier, FormatVerifier, CompositeVerifier
from transformer_impl.eval import BenchmarkEvaluator, MultipleChoiceExample, GenerativeExample, TransformerLMEvalWrapper


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _MockTok:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str) -> list[int]:
        return [(ord(c) % 60) + 2 for c in text] or [2]

    def decode(self, ids: list[int]) -> str:
        return "<think>solving</think> \\boxed{42}"


def _make_cfg(stage="reward_model"):
    cfg = config_from_dict({
        "name": f"test_{stage}",
        "model": {
            "d_model": 32, "num_layers": 2, "dropout": 0.0,
            "attention": {"type": "mha", "num_heads": 4},
            "ffn": {"type": "swiglu", "d_ff": 64},
            "position": {"type": "rope", "max_len": 128},
        },
        "training": {"batch_size": 2, "learning_rate": 1e-3, "weight_decay": 0.0, "scheduler": "constant"},
    })
    st = getattr(cfg, stage)
    st.enabled = True
    st.max_steps = 2
    st.warmup_steps = 0
    st.eval_steps = 0
    st.save_steps = 0
    st.log_interval = 1
    st.mixed_precision = None
    if stage == "ppo":
        st.max_gen_length = 6
    if stage == "grpo":
        st.group_size = 3
        st.max_gen_length = 6
        st.reward_fn = "composite"
        st.reward_fn_config = {"verifiers": [{"name": "math", "weight": 0.7}, {"name": "format", "weight": 0.3}]}
    return cfg


def test_bradley_terry_loss():
    r_c = torch.tensor([2.0, 1.5, 3.0])
    r_r = torch.tensor([0.5, 0.2, 1.0])
    loss, metrics = bradley_terry_loss(r_c, r_r, margin=0.1)
    assert loss.item() > 0.0
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["reward_margin"] > 0.0


def test_reward_model_trainer_and_ppo_with_real_rm():
    cfg_rm = _make_cfg("reward_model")
    backbone = Transformer(cfg_rm, vocab_size=64)
    rm = RewardModel(backbone, pad_token_id=0)
    ds = DatasetOutput(
        train_data=[{"chosen": [2, 3, 4, 5], "rejected": [6, 7, 8, 9]}] * 4,
        test_data=[{"chosen": [2, 3, 4, 5], "rejected": [6, 7, 8, 9]}] * 2,
        vocab_size=64, pad_token_id=0, tokenizer=_MockTok(),
    )
    trainer = RewardModelTrainer(cfg_rm, rm, ds, DEVICE)
    loss = trainer.train_step({"chosen": [[2, 3, 4, 5], [2, 3, 4, 0]], "rejected": [[6, 7, 8, 9], [6, 7, 0, 0]]})
    assert loss.item() > 0.0 and not torch.isnan(loss)

    with tempfile.TemporaryDirectory() as tmp:
        rm_path = os.path.join(tmp, "rm.pt")
        rm.save(rm_path)

        cfg_ppo = _make_cfg("ppo")
        cfg_ppo.ppo.reward_model_path = rm_path
        ppo_model = Transformer(cfg_ppo, vocab_size=64)
        ppo_ds = DatasetOutput(
            train_data=[{"prompt": [2, 3, 4]}] * 4,
            test_data=[{"prompt": [2, 3, 4]}] * 2,
            vocab_size=64, pad_token_id=0, tokenizer=_MockTok(),
        )
        ppo_trainer = PPOTrainer(cfg_ppo, ppo_model, ppo_ds, DEVICE)
        assert ppo_trainer.reward_model is not None
        ppo_loss = ppo_trainer.train_step({"prompt": torch.tensor([[2, 3, 4], [5, 6, 7]])})
        assert not torch.isnan(ppo_loss)
        eval_loss = ppo_trainer.eval_step({"prompt": torch.tensor([[2, 3, 4]])})
        assert not torch.isnan(eval_loss)


def test_math_verifier():
    v = MathVerifier()
    assert v.verify("Let's compute. Final answer: \\boxed{42}", "42") == 1.0
    assert v.verify("Step 1... #### 1,234.5", "1234.5") == 1.0
    assert v.verify("Therefore \\boxed{\\frac{1}{2}}", "0.5") == 1.0
    assert v.verify("The answer is \\boxed{41}", "42") == 0.0
    assert v.verify("No numbers here", "42") == 0.0


def test_code_verifier_pass_fail_timeout():
    v = CodeVerifier({"timeout": 2.0})
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    assert v.verify(good, ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]) == 1.0

    partial = "```python\ndef f(x):\n    return x * 2\n```"
    score_p = v.verify(partial, ["assert f(2) == 4", "assert f(3) == 99"])
    assert 0.1 < score_p < 1.0

    bad_syntax = "def broken(:"
    assert v.verify(bad_syntax, ["assert True"]) == 0.0

    infinite = "```python\nwhile True:\n    pass\n```"
    assert v.verify(infinite, ["assert True"]) == 0.1


def test_format_and_composite_verifier():
    fv = FormatVerifier()
    assert fv.verify("<think>step</think> \\boxed{42}") == 1.0
    assert fv.verify("just 42") == 0.5
    cv = CompositeVerifier({"verifiers": [{"name": "math", "weight": 0.7}, {"name": "format", "weight": 0.3}]})
    assert cv.verify("<think>done</think> \\boxed{42}", "42") == pytest.approx(1.0)
    assert cv.verify("<think>done</think> \\boxed{99}", "42") == pytest.approx(0.3)


def test_grpo_true_group_size():
    cfg = _make_cfg("grpo")
    model = Transformer(cfg, vocab_size=64)
    ds = DatasetOutput(
        train_data=[{"input_ids": [2, 3, 4], "answer_num": "42"}] * 2,
        test_data=[{"input_ids": [2, 3, 4]}] * 1,
        vocab_size=64, pad_token_id=0, tokenizer=_MockTok(),
    )
    trainer = GRPOTrainer(cfg, model, ds, DEVICE)
    prompt = torch.tensor([[2, 3, 4]], device=DEVICE)
    group = trainer._generate_group(prompt)
    assert group.shape[0] == cfg.grpo.group_size == 3
    loss = trainer.train_step({"input_ids": torch.tensor([[2, 3, 4], [5, 6, 7]]), "answer_num": ["42", "99"]})
    assert not torch.isnan(loss)


def test_benchmark_evaluator_and_lm_eval_adapter():
    cfg = _make_cfg("pretrain")
    model = Transformer(cfg, vocab_size=64).to(DEVICE).eval()
    tok = _MockTok()
    ev = BenchmarkEvaluator(model, tok, device=DEVICE)

    mc_res = ev.evaluate_multiple_choice([
        MultipleChoiceExample(prompt="Capital of France:", choices=["Paris", "Berlin"], label=0),
        MultipleChoiceExample(prompt="2 + 2 =", choices=["3", "4", "5"], label=1),
    ])
    assert 0.0 <= mc_res["accuracy"] <= 1.0
    assert mc_res["num_examples"] == 2.0

    gen_res = ev.evaluate_generative([
        GenerativeExample(prompt="Compute 6*7", reference="42"),
    ], verifier_name="math", max_new_tokens=4)
    assert gen_res["pass@1"] == pytest.approx(1.0)

    adapter = TransformerLMEvalWrapper(model, tok, device=DEVICE)
    ll = adapter.loglikelihood([("hello", "world")])
    assert len(ll) == 1 and isinstance(ll[0][0], float) and isinstance(ll[0][1], bool)
    rolling = adapter.loglikelihood_rolling([("hello world",)])
    assert len(rolling) == 1 and isinstance(rolling[0], float)
    gen = adapter.generate_until([("hi", {"max_gen_toks": 4, "until": ["</think>"]})])
    assert len(gen) == 1 and isinstance(gen[0], str)


def test_evaluate_perplexity_word_ppl_and_bpb():
    cfg = _make_cfg("pretrain")
    model = Transformer(cfg, vocab_size=64).to(DEVICE).eval()
    tok = _MockTok()
    ev = BenchmarkEvaluator(model, tok, device=DEVICE)
    res = ev.evaluate_perplexity(["The quick brown fox jumps over the lazy dog." * 5], max_length=32, stride=16)
    assert res["token_ppl"] > 1.0
    assert res["word_ppl"] > 1.0
    assert res["bpb"] > 0.0
    assert res["num_tokens"] > 0
