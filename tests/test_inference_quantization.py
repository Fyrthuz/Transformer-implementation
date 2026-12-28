"""Tests for Phase 4: Unified KV-Cache equivalence, Speculative Decoding (draft + MTP),
Continuous Batching Engine, Quantization (RTN INT8/INT4, AWQ, GPTQ), and Serving API.
"""
import pytest
import torch
from fastapi.testclient import TestClient

from transformer_impl.config import config_from_dict
from transformer_impl.model import Transformer
from transformer_impl.inference import speculative_generate, InferenceEngine
from transformer_impl.quantization import (
    QuantizedLinear,
    quantize_model_rtn,
    quantize_model_awq,
    quantize_model_gptq,
    model_memory_bytes,
)
from transformer_impl.serving import create_app


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _CharMockTokenizer:
    eos_token_id = 999

    def encode(self, text: str) -> list[int]:
        return [(ord(c) % 60) + 2 for c in text] or [2]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr((i % 26) + 97) for i in ids)


def _make_model(attn_type="mha", pos_type="rope", **extra):
    cfg_dict = {
        "name": "test_inf",
        "model": {
            "d_model": 64,
            "num_layers": 2,
            "dropout": 0.0,
            "attention": {
                "type": attn_type,
                "num_heads": 4,
                "num_kv_heads": 2,
                "window_size": 8,
                "d_state": 8,
                "expand_factor": 2,
                "d_conv": 3,
                "kv_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "headdim": 16,
                "chunk_size": 4,
                "use_flash_attention": False,
            },
            "ffn": {"type": "swiglu", "d_ff": 128},
            "position": {"type": pos_type, "max_len": 128},
        },
    }
    cfg_dict["model"].update(extra)
    cfg = config_from_dict(cfg_dict)
    m = Transformer(cfg, vocab_size=64).to(DEVICE).eval()
    return m


# ---------------------------------------------------------------------------
# Strict KV-Cache / Recurrent State Cache equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "attn_type,pos_type",
    [
        ("mha", "rope"),
        ("mha", "alibi"),
        ("mha", "yarn"),
        ("mqa", "rope"),
        ("gqa", "rope"),
        ("mla", "rope"),
        ("diff_attn", "rope"),
        ("window", "rope"),
        ("mamba", "none"),
        ("mamba2", "none"),
        ("ssm", "none"),
        ("gated_deltanet", "none"),
        ("linear", "none"),
    ],
)
def test_kv_cache_greedy_equivalence(attn_type, pos_type):
    torch.manual_seed(123)
    model = _make_model(attn_type=attn_type, pos_type=pos_type)
    prompt = torch.randint(0, 64, (1, 7), device=DEVICE)
    # Note: WindowAttention with window_size=8 handles exact equivalence for total len <= window_size
    new_toks = 6 if attn_type != "window" else 1
    out_no_cache = model.generate(prompt, max_new_tokens=new_toks, temperature=0.0, device=DEVICE, use_cache=False)
    out_cache = model.generate(prompt, max_new_tokens=new_toks, temperature=0.0, device=DEVICE, use_cache=True)
    assert torch.equal(out_no_cache, out_cache), (
        f"Mismatch for {attn_type}+{pos_type}: no_cache={out_no_cache.tolist()} vs cache={out_cache.tolist()}"
    )


def test_looped_transformer_kv_cache_equivalence():
    torch.manual_seed(7)
    model = _make_model(
        architecture="looped",
        looped={"prelude_layers": 1, "core_layers": 1, "coda_layers": 1, "num_loops": 3, "halting_type": "fixed"},
    )
    prompt = torch.randint(0, 64, (1, 6), device=DEVICE)
    out_no = model.generate(prompt, max_new_tokens=5, temperature=0.0, device=DEVICE, use_cache=False)
    out_yes = model.generate(prompt, max_new_tokens=5, temperature=0.0, device=DEVICE, use_cache=True)
    assert torch.equal(out_no, out_yes)


# ---------------------------------------------------------------------------
# Speculative Decoding (External Draft + Native MTP)
# ---------------------------------------------------------------------------

def test_speculative_decoding_exact_when_draft_equals_target():
    torch.manual_seed(42)
    target = _make_model(attn_type="gqa", pos_type="rope")
    prompt = torch.randint(0, 64, (1, 6), device=DEVICE)

    ref = target.generate(prompt, max_new_tokens=12, temperature=0.0, device=DEVICE, use_cache=True)
    spec_out, stats = speculative_generate(
        target_model=target,
        input_ids=prompt,
        draft_model=target,
        max_new_tokens=12,
        gamma=4,
        temperature=0.0,
        device=DEVICE,
    )
    assert torch.equal(ref, spec_out)
    assert stats["acceptance_rate"] == pytest.approx(1.0)


def test_speculative_decoding_with_mtp():
    torch.manual_seed(42)
    target = _make_model(attn_type="mla", pos_type="rope", mtp_num_heads=3)
    prompt = torch.randint(0, 64, (1, 6), device=DEVICE)

    ref = target.generate(prompt, max_new_tokens=10, temperature=0.0, device=DEVICE, use_cache=True)
    spec_out, stats = speculative_generate(
        target_model=target,
        input_ids=prompt,
        draft_model=None,
        max_new_tokens=10,
        gamma=3,
        temperature=0.0,
        device=DEVICE,
    )
    assert torch.equal(ref, spec_out), f"Ref: {ref.tolist()} vs Spec: {spec_out.tolist()}"
    assert stats["drafted_tokens"] > 0


# ---------------------------------------------------------------------------
# Continuous Batching Engine
# ---------------------------------------------------------------------------

def test_continuous_batching_matches_sequential():
    torch.manual_seed(0)
    model = _make_model(attn_type="mha", pos_type="rope")
    tok = _CharMockTokenizer()
    engine = InferenceEngine(model, tok, device=DEVICE, max_batch_size=2)

    p1 = [3, 4, 5, 6]
    p2 = [7, 8, 9, 10, 11, 12]
    p3 = [13, 14]
    reqs = engine.generate_batch([p1, p2, p3], max_new_tokens=6, temperature=0.0)

    for p, req in zip([p1, p2, p3], reqs):
        expected = model.generate(
            torch.tensor([p], device=DEVICE), max_new_tokens=6, temperature=0.0, device=DEVICE, use_cache=True,
        )[0, len(p):].tolist()
        assert req.generated_ids == expected


# ---------------------------------------------------------------------------
# Quantization: RTN INT8/INT4, AWQ, GPTQ
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method,bits", [("rtn", 8), ("rtn", 4), ("awq", 4), ("gptq", 4)])
def test_quantization_methods(method, bits):
    torch.manual_seed(11)
    model = _make_model(attn_type="mha", pos_type="rope")
    orig_mem = model_memory_bytes(model)
    calib = [torch.randint(0, 64, (2, 16), device=DEVICE) for _ in range(3)]

    if method == "rtn":
        qmodel = quantize_model_rtn(model, bits=bits, group_size=32)
    elif method == "awq":
        qmodel = quantize_model_awq(model, calib, bits=bits, group_size=32, n_grid=5, device=DEVICE)
    else:
        qmodel = quantize_model_gptq(model, calib, bits=bits, group_size=32, block_size=16, device=DEVICE)

    q_mem = model_memory_bytes(qmodel)
    assert any(isinstance(m, QuantizedLinear) for m in qmodel.modules())
    assert q_mem < orig_mem, f"Expected smaller memory: {q_mem} vs {orig_mem}"

    x = calib[0]
    mask = model.generate_causal_mask(x.size(1), DEVICE)
    with torch.no_grad():
        y_orig = model(x, mask=mask)
        y_q = qmodel(x, mask=mask)
    assert not torch.isnan(y_q).any()
    cos_sim = torch.nn.functional.cosine_similarity(y_orig.flatten(), y_q.flatten(), dim=0).item()
    assert cos_sim > 0.85, f"{method}-{bits} cosine similarity too low: {cos_sim:.4f}"


# ---------------------------------------------------------------------------
# FastAPI Serving API
# ---------------------------------------------------------------------------

def test_serving_api_endpoints():
    torch.manual_seed(0)
    model = _make_model(attn_type="gqa", pos_type="rope")
    tok = _CharMockTokenizer()
    engine = InferenceEngine(model, tok, device=DEVICE, max_batch_size=4)
    app = create_app(engine, model_name="test-gqa")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    assert r_models.json()["data"][0]["id"] == "test-gqa"

    r_comp = client.post("/v1/completions", json={"prompt": "hello", "max_tokens": 5, "temperature": 0.0})
    assert r_comp.status_code == 200
    body = r_comp.json()
    assert body["choices"][0]["text"]
    assert body["usage"]["completion_tokens"] == 5

    r_stream = client.post("/v1/completions", json={"prompt": "hello", "max_tokens": 4, "temperature": 0.0, "stream": True})
    assert r_stream.status_code == 200
    assert "data: [DONE]" in r_stream.text

    r_chat = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.0},
    )
    assert r_chat.status_code == 200
    assert r_chat.json()["choices"][0]["message"]["role"] == "assistant"

    r_chat_stream = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.0, "stream": True},
    )
    assert r_chat_stream.status_code == 200
    assert "no-cache" in r_chat_stream.headers.get("cache-control", "")
    assert "data: [DONE]" in r_chat_stream.text
    assert "<eos>" not in r_chat_stream.text

    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code == 204

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "text/html" in r_ui.headers.get("content-type", "")
    assert "/v1/chat/completions" in r_ui.text
    assert "num_loops" in r_ui.text
    assert "<think>" in r_ui.text

    # Early-closed stream_request cleans up active & waiting slots immediately
    gen = engine.stream_request(prompt="hello", max_new_tokens=10, temperature=0.0)
    next(gen)
    gen.close()
    assert len(engine.active) == 0
    assert len(engine.waiting) == 0


def test_tir_safe_calculator_and_engine_injection():
    from transformer_impl.inference import safe_eval_math_expr
    assert safe_eval_math_expr("12 * 3") == "36"
    assert safe_eval_math_expr("(14 + 6) * 3 - 8") == "52"
    assert safe_eval_math_expr("10 / 4") == "2.5"
    assert safe_eval_math_expr("10 / 0") is None
    assert safe_eval_math_expr("2 ** 100") is None
    assert safe_eval_math_expr("__import__('os').system('ls')") is None

    # Test InferenceEngine TIR trigger hook directly
    class _StrTok:
        pad_token_id = 0
        eos_token_id = 1
        def encode(self, s): return [ord(c) for c in s]
        def decode(self, ids): return "".join(chr(i) for i in ids if 0 < i < 128)

    model = _make_model(attn_type="mha", pos_type="rope")
    eng = InferenceEngine(model, _StrTok(), device=DEVICE)
    from transformer_impl.inference.engine import GenerationRequest
    req = GenerationRequest(
        request_id="tir-1",
        prompt_ids=[ord("x")],
        max_new_tokens=64,
        enable_calculator=True,
        generated_ids=[ord(c) for c in "Step 1: <<12*3="],
    )
    eng._maybe_inject_calculator(req)
    injected = "".join(chr(i) for i in req.pending_injected)
    assert injected == "36>>", f"Expected '36>>', got {injected!r}"
    # Verify Web UI renders TIR checkbox
    app = create_app(eng, model_name="tir-test")
    ui_html = TestClient(app).get("/").text
    assert "ctrl-calc" in ui_html
    assert "enable_calculator" in ui_html


