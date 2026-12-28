"""Offline unit tests for the Agentic Cybersecurity layer (tools, engine, API, datasets, GRPO, benchmark)."""
import base64
import json
import os
import tempfile
import httpx
import torch
from fastapi.testclient import TestClient

from transformer_impl.config import (
    ExperimentConfig, ModelConfig, AttentionConfig, FFNConfig, PositionConfig,
    DatasetConfig, TrainConfig, GRPOConfig,
)
from transformer_impl.model import Transformer
from transformer_impl.agents import (
    TOOL_RESP_OPEN,
    TOOL_RESP_CLOSE,
    format_tool_call,
    format_tool_response,
    parse_tool_calls,
    strip_tool_blocks,
    build_default_cyber_registry,
    AgentLoop,
)
from transformer_impl.datasets import get_dataset_preparer
from transformer_impl.datasets.cyber_agent import _tokenize_agent_trajectory, _gen_agent_scenario
from transformer_impl.datasets.tokenizer import train_bpe_tokenizer
from transformer_impl.distillation import TeacherSyntheticGenerator
from transformer_impl.eval import BenchmarkEvaluator
from transformer_impl.inference import InferenceEngine
from transformer_impl.serving.server import create_app, _format_chat_prompt, ChatMessage
from transformer_impl.trainers import GRPOTrainer
from transformer_impl.verifiers import get_verifier


def test_protocol_format_parse_strip():
    tc = format_tool_call("compute_cvss", {"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"})
    tr = format_tool_response("compute_cvss", {"score": 10.0, "severity": "CRITICAL"})
    txt = f"<think>Check score.</think>\n{tc}\n{tr}\nFinal score is 10.0."
    parsed = parse_tool_calls(txt)
    assert len(parsed) == 1
    assert parsed[0]["name"] == "compute_cvss"
    assert parsed[0]["arguments"]["vector"].startswith("CVSS:3.1/")

    # Malformed JSON ignored safely
    assert parse_tool_calls("<tool_call>{broken json</tool_call>") == []
    stripped = strip_tool_blocks(txt)
    assert "<tool_call>" not in stripped and "<tool_response>" not in stripped
    assert "Final score is 10.0." in stripped


def test_all_eight_defensive_sandbox_tools():
    reg = build_default_cyber_registry()
    assert len(reg.list_names()) == 8

    # 1. compute_cvss
    r = reg.execute("compute_cvss", {"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"})
    assert r["score"] == 10.0 and r["severity"] == "CRITICAL"

    # 2. inspect_cidr
    r = reg.execute("inspect_cidr", {"cidr": "192.168.1.45/24"})
    assert r["network"] == "192.168.1.0" and r["broadcast"] == "192.168.1.255" and r["usable_hosts"] == 254

    # 3. lookup_cve
    r = reg.execute("lookup_cve", {"cve_id": "cve-2021-44228"})
    assert r["found"] is True and r["name"] == "Log4Shell"
    assert reg.execute("lookup_cve", {"cve_id": "CVE-9999-99999"})["found"] is False

    # 4. lookup_mitre
    r = reg.execute("lookup_mitre", {"technique_id": "T1059.001"})
    assert r["found"] is True and "PowerShell" in r["name"]

    # 5. lookup_cwe
    r = reg.execute("lookup_cwe", {"cwe_id": "CWE-89"})
    assert r["found"] is True and "SQL Injection" in r["name"]

    # 6. validate_sigma
    bad = reg.execute("validate_sigma", {"rule_yaml": "title: Missing\nlogsource:\n  category: process_creation"})
    assert bad["valid"] is False and len(bad["errors"]) >= 1
    good = reg.execute("validate_sigma", {"rule_yaml": "title: OK\nlogsource:\n  category: process_creation\ndetection:\n  sel:\n    Image: cmd.exe\n  condition: sel"})
    assert good["valid"] is True

    # 7. decode_base64 (UTF-16LE PowerShell)
    b64 = base64.b64encode("Write-Host 'test'".encode("utf-16le")).decode("ascii")
    dec = reg.execute("decode_base64", {"payload": b64})
    assert "Write-Host" in dec["decoded"] and dec["encoding"] == "utf-16le"

    # 8. query_siem_logs
    siem = reg.execute("query_siem_logs", {"query": "CVE-2021-44228"})
    assert siem["count"] >= 1

    # Unknown tool & error safety
    unk = reg.execute("rm_rf_root", {})
    assert "error" in unk


def test_agent_verifier_scoring():
    v = get_verifier("cyber_agent")
    good = (
        f"{format_tool_call('compute_cvss', {'vector': 'CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H'})}\n"
        f"{format_tool_response('compute_cvss', {'score': 10.0, 'severity': 'CRITICAL'})}\n"
        "Result: \\boxed{10.0} (CRITICAL)"
    )
    ref = {
        "require_tool": True,
        "expected_tools": ["compute_cvss"],
        "task_type": "cvss",
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H",
    }
    assert v.verify(good, ref) == 1.0

    # Malformed call & wrong answer -> 0.0
    assert v.verify("<tool_call>{broken</tool_call> wrong", ref) == 0.0

    # No-tool negative case
    assert v.verify("Least privilege limits blast radius.", {"require_tool": False}) == 1.0
    assert v.verify(f"{format_tool_call('lookup_cwe', {'cwe_id': 'CWE-89'})}\nLeast privilege.", {"require_tool": False}) == 0.2


def test_sft_cyber_agent_masks_tool_response_labels():
    with tempfile.TemporaryDirectory() as tmp:
        tok_path = os.path.join(tmp, "tok.json")
        samples = [
            "System: tools <tool_call> </tool_call> <tool_response> </tool_response> compute_cvss CWE-89",
            '{"name": "lookup_cve", "arguments": {"cve_id": "CVE-2021-44228"}}',
            '{"name": "lookup_cve", "result": {"found": true, "cvss": 10.0}}',
        ]
        tok = train_bpe_tokenizer(samples * 30, vocab_size=512, cache_path=tok_path, split_digits=True)

        prompt = "System: tools\nUser: Triage CVE-2021-44228\nAssistant:\n"
        tc = format_tool_call("lookup_cve", {"cve_id": "CVE-2021-44228"})
        tr = format_tool_response("lookup_cve", {"found": True, "cvss": 10.0})
        asst = f"{tc}\n{tr}\nSummary: Log4Shell."

        enc = _tokenize_agent_trajectory(prompt, asst, tok, max_seq_len=256)
        assert enc is not None
        p_len = len(tok.encode(prompt))
        tc_len = len(tok.encode(tc))
        # Prompt is strictly masked
        assert all(x == -100 for x in enc["labels"][:p_len])
        # Tool call emitted by assistant is UNMASKED
        assert any(x != -100 for x in enc["labels"][p_len: p_len + tc_len])
        # Tool response injected by environment is strictly masked to -100
        tr_ids = tok.encode(tr)
        full_ids = enc["input_ids"]
        found = False
        for i in range(len(full_ids) - len(tr_ids) + 1):
            if full_ids[i: i + len(tr_ids)] == tr_ids:
                assert all(x == -100 for x in enc["labels"][i: i + len(tr_ids)])
                found = True
                break
        assert found, "Could not locate <tool_response> span inside input_ids"


def test_agent_datasets_and_distill_data():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = {
            "vocab_size": 32000, "max_seq_len": 768,
            "max_train_chunks": 24, "max_test_chunks": 6,
            "cache_dir": "./data" if os.path.exists("./data/chatgpt_bilingual_v32000_bpe.json") else tmp,
            "seed": 42,
        }
        for name in ("sft_cyber_agent", "dpo_cyber_agent", "grpo_cyber_agent"):
            ds = get_dataset_preparer(name)().prepare(cfg)
            assert len(ds.train_data) > 0, f"{name} train empty"
            assert len(ds.test_data) > 0, f"{name} test empty"

        # Distill synthetic agent generator (dry-run + mock HTTP ReAct loop)
        import random
        rng = random.Random(0)
        sc = _gen_agent_scenario(rng, 0)
        v = get_verifier("cyber_agent")
        out_path = os.path.join(tmp, "agent_dry.jsonl")
        dry = TeacherSyntheticGenerator(dry_run=True)
        rows = dry.generate_agent_dataset([sc], verifier=v, min_score=0.9, output_path=out_path)
        assert len(rows) == 1 and rows[0]["verified_score"] == 1.0

        step = {"n": 0}
        def mock_handler(request: httpx.Request) -> httpx.Response:
            step["n"] += 1
            if step["n"] == 1:
                content = format_tool_call("lookup_cwe", {"cwe_id": "CWE-89"})
            else:
                content = "CWE-89 is SQL Injection. \\boxed{CWE-89}"
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        gen = TeacherSyntheticGenerator(base_url="http://mock/v1", model="mock", transport=httpx.MockTransport(mock_handler))
        sc_cwe = _gen_agent_scenario(rng, 3)
        cwe_ref = {"require_tool": True, "expected_tools": ["lookup_cwe"], "task_type": "mitre_cwe", "expected": "CWE-89"}
        sc_cwe["reference"] = cwe_ref
        rows_mock = gen.generate_agent_dataset([sc_cwe], verifier=v, min_score=0.9)
        assert len(rows_mock) == 1 and TOOL_RESP_OPEN in rows_mock[0]["response"] and step["n"] == 2


def test_inference_engine_live_tool_injection():
    with tempfile.TemporaryDirectory() as tmp:
        tok_path = os.path.join(tmp, "tok.json")
        tc_str = format_tool_call("compute_cvss", {"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"})
        tok = train_bpe_tokenizer(
            [tc_str, format_tool_response("compute_cvss", {"score": 10.0, "severity": "CRITICAL"}), "done"],
            vocab_size=256, cache_path=tok_path, split_digits=True,
        )
        tc_ids = tok.encode(tc_str)
        done_ids = tok.encode(" done")

        class _StubModel(torch.nn.Module):
            def __init__(self, seq):
                super().__init__()
                self.seq = list(seq)
                self.ptr = 0
                self.cfg = ExperimentConfig(model=ModelConfig(d_model=16, num_layers=1, position=PositionConfig(max_len=512)))

            def generate_causal_mask(self, seq_len, device):
                return torch.ones((1, seq_len, seq_len), device=device)

            def _sample_next_token(self, logits, **kwargs):
                if self.ptr < len(self.seq):
                    tid = self.seq[self.ptr]
                    self.ptr += 1
                else:
                    tid = done_ids[0]
                return torch.tensor([[tid]], device=logits.device)

            def forward(self, x, mask=None, past_key_values=None, use_cache=False, num_loops=None):
                logits = torch.zeros((x.size(0), x.size(1), tok.vocab_size), device=x.device)
                if use_cache:
                    return logits, None
                return logits

        model = _StubModel(tc_ids)
        engine = InferenceEngine(model, tokenizer=tok, device="cpu")
        finished = engine.generate_batch(["User: score?\nAssistant:\n"], max_new_tokens=220, enable_tools=True, max_tool_calls=1)[0]
        decoded = tok.decode(finished.generated_ids)
        assert TOOL_RESP_OPEN in decoded and TOOL_RESP_CLOSE in decoded
        assert "10.0" in decoded and "CRITICAL" in decoded


def test_server_openai_tools_and_role_tool():
    with tempfile.TemporaryDirectory() as tmp:
        tok_path = os.path.join(tmp, "tok.json")
        tc_str = format_tool_call("lookup_cve", {"cve_id": "CVE-2021-44228"})
        tok = train_bpe_tokenizer([tc_str, "Log4Shell critical CVE"], vocab_size=256, cache_path=tok_path, split_digits=True)
        tc_ids = tok.encode(tc_str)

        class _FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ptr = 0
                self.cfg = ExperimentConfig(model=ModelConfig(d_model=16, num_layers=1, position=PositionConfig(max_len=512)))

            def generate_causal_mask(self, seq_len, device):
                return torch.ones((1, seq_len, seq_len), device=device)

            def _sample_next_token(self, logits, **kwargs):
                tid = tc_ids[self.ptr] if self.ptr < len(tc_ids) else tok.eos_token_id
                self.ptr += 1
                return torch.tensor([[tid]], device=logits.device)

            def forward(self, x, mask=None, past_key_values=None, use_cache=False, num_loops=None):
                logits = torch.zeros((x.size(0), x.size(1), tok.vocab_size), device=x.device)
                return (logits, None) if use_cache else logits

        # Check prompt formatting for role="tool"
        formatted = _format_chat_prompt(
            [
                ChatMessage(role="user", content="Check CVE"),
                ChatMessage(role="assistant", tool_calls=[{"function": {"name": "lookup_cve", "arguments": '{"cve_id":"CVE-2021-44228"}'}}]),
                ChatMessage(role="tool", name="lookup_cve", content='{"cvss": 10.0}'),
            ],
            tools=build_default_cyber_registry().to_openai_tools(),
        )
        assert "Tools:" in formatted
        assert "<tool_call>" in formatted
        assert "<tool_response>" in formatted

        engine = InferenceEngine(_FakeModel(), tokenizer=tok, device="cpu")
        app = create_app(engine, model_name="cyber-agent-test")
        client = TestClient(app)

        resp = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "Lookup CVE-2021-44228"}],
            "tools": build_default_cyber_registry().to_openai_tools(),
            "max_tokens": 64,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["choices"][0]["finish_reason"] == "tool_calls"
        tcs = data["choices"][0]["message"]["tool_calls"]
        assert len(tcs) == 1 and tcs[0]["function"]["name"] == "lookup_cve"
        assert json.loads(tcs[0]["function"]["arguments"])["cve_id"] == "CVE-2021-44228"


def test_multiturn_grpo_with_tools_and_benchmark():
    with tempfile.TemporaryDirectory() as tmp:
        tok_path = os.path.join(tmp, "tok.json")
        seed_texts = [
            _gen_agent_scenario(__import__("random").Random(i), i)["prompt"]
            + _gen_agent_scenario(__import__("random").Random(i), i)["response"]
            for i in range(24)
        ]
        train_bpe_tokenizer(seed_texts, vocab_size=1024, cache_path=tok_path, split_digits=True)
        ds = get_dataset_preparer("grpo_cyber_agent")().prepare({
            "vocab_size": 1024, "max_seq_len": 768,
            "max_train_chunks": 12, "max_test_chunks": 4,
            "tokenizer_path": tok_path, "seed": 42,
        })
        cfg = ExperimentConfig(
            name="test_agent_grpo",
            model=ModelConfig(
                d_model=32, num_layers=1, dropout=0.0, norm_type="rmsnorm", norm_placement="pre",
                attention=AttentionConfig(type="mha", num_heads=4),
                ffn=FFNConfig(type="swiglu", d_ff=64),
                position=PositionConfig(type="rope", max_len=768),
            ),
            dataset=DatasetConfig(name="grpo_cyber_agent", vocab_size=ds.vocab_size, max_seq_len=768),
            training=TrainConfig(batch_size=1, learning_rate=1e-4, tf32=False, fused_adamw=False, pin_memory=False),
            grpo=GRPOConfig(
                enabled=True, group_size=2, max_gen_length=24, dr_grpo=True,
                enable_tools=True, max_tool_calls=2, reward_fn="cyber_agent",
                mixed_precision=None, max_steps=1, log_interval=1, eval_steps=0, save_steps=0, eval_reasoning_samples=2,
            ),
        )
        model = Transformer(cfg, ds.vocab_size)
        trainer = GRPOTrainer(cfg, model, ds, device="cpu")
        trainer.ckpt_dir = os.path.join(tmp, "ckpts")
        os.makedirs(trainer.ckpt_dir, exist_ok=True)
        trainer.train()
        assert trainer.global_step == 1
        trainer.cleanup()

        ev = BenchmarkEvaluator(model, ds.tokenizer, device="cpu")
        res = ev.run_task("cyber_agent", limit=3, max_new_tokens=16)
        assert "pass@1" in res and "mean_score" in res and "tool_valid_rate" in res and res["num_examples"] == 3.0


def test_cve_sqlite_index_and_lookup_integration():
    from transformer_impl.agents import CVEIndex, build_cve_sqlite_index
    sample_rows = [
        {
            "CVE-ID": "CVE-2025-0001",
            "CVSS-V3": "9.1",
            "CVSS-V4": "9.3",
            "CVSS-V2": "",
            "SEVERITY": "CRITICAL",
            "CWE-ID": "CWE-89",
            "DESCRIPTION": "SQL injection in demo portal affecting admin@demo.org.",
        },
        {
            "CVE-ID": "CVE-2025-0002",
            "CVSS-V3": "6.5",
            "CVSS-V4": "",
            "CVSS-V2": "",
            "SEVERITY": "MEDIUM",
            "CWE-ID": "CWE-79",
            "DESCRIPTION": "Reflected XSS in search view on https://demo.example.org/search.",
        },
    ]
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "cve_test.sqlite")
        info = build_cve_sqlite_index(output_path=db_path, rows_iter=sample_rows, sanitize=True)
        assert info["rows"] == 2
        idx = CVEIndex(db_path)
        assert idx.exists() and idx.count() == 2
        hit = idx.lookup("cve-2025-0001")
        assert hit is not None and hit["cwe"] == "CWE-89" and hit["cvss"] == 9.1
        assert "admin@demo.org" not in hit["summary"]
        assert len(idx.search("CWE-79")) == 1
        assert len(idx.sample(n=2, seed=7)) == 2

        reg = build_default_cyber_registry(cve_db_path=db_path)
        tool_hit = reg.execute("lookup_cve", {"cve_id": "CVE-2025-0001"})
        assert tool_hit["found"] is True and tool_hit["severity"] == "CRITICAL"


def test_tool_pack_registry_extensibility():
    from transformer_impl.agents import (
        TOOL_PACK_REGISTRY, ToolRegistry, ToolSpec, register_tool_pack, get_tool_pack,
    )
    pack_name = "_test_dummy_domain_pack"
    try:
        @register_tool_pack(pack_name)
        def _build_dummy():
            reg = ToolRegistry()
            reg.register(ToolSpec(
                name="ping_tool",
                description="Return ok.",
                parameters={"type": "object", "properties": {"x": {"type": "string"}}},
                handler=lambda x="": {"pong": x},
            ))
            return reg

        assert pack_name in TOOL_PACK_REGISTRY
        reg = get_tool_pack(pack_name)
        assert reg.execute("ping_tool", {"x": "hello"}) == {"pong": "hello"}
    finally:
        TOOL_PACK_REGISTRY.pop(pack_name, None)


def test_dpo_average_log_prob_normalization():
    from transformer_impl.config import DPOConfig
    from transformer_impl.trainers import DPOTrainer
    from transformer_impl.datasets.base import DatasetOutput

    cfg_sum = ExperimentConfig(
        name="dpo_sum",
        model=ModelConfig(d_model=16, num_layers=1, attention=AttentionConfig(type="mha", num_heads=2), ffn=FFNConfig(type="swiglu", d_ff=32), position=PositionConfig(type="rope", max_len=64)),
        dataset=DatasetConfig(vocab_size=32, max_seq_len=32),
        training=TrainConfig(batch_size=1, learning_rate=1e-4, tf32=False, fused_adamw=False, pin_memory=False),
        dpo=DPOConfig(enabled=True, beta=0.2, average_log_prob=False, mixed_precision=None),
    )
    cfg_avg = ExperimentConfig(
        name="dpo_avg",
        model=cfg_sum.model, dataset=cfg_sum.dataset, training=cfg_sum.training,
        dpo=DPOConfig(enabled=True, beta=0.2, average_log_prob=True, mixed_precision=None),
    )
    model = Transformer(cfg_sum, vocab_size=32).eval()
    ds = DatasetOutput(train_data=[], test_data=[], vocab_size=32, pad_token_id=0, tokenizer=None)
    t_sum = DPOTrainer(cfg_sum, model, ds, device="cpu")
    t_avg = DPOTrainer(cfg_avg, model, ds, device="cpu")
    inp = torch.randint(1, 32, (1, 21))
    lp_sum = t_sum._batch_log_probs(model, inp)
    lp_avg = t_avg._batch_log_probs(model, inp)
    assert torch.isclose(lp_avg, lp_sum / 20.0, atol=1e-5)
    t_sum.cleanup()
    t_avg.cleanup()
