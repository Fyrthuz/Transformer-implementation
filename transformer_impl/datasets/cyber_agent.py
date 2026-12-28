"""Bilingual (EN+ES) Multi-Turn Agentic Cybersecurity Datasets (`cyber_agent`).

Executes the real read-only defensive sandbox (`build_default_cyber_registry()`) so every
`<tool_response>...</tool_response>` matches actual tool output 100%, and masks ALL
`<tool_response>` spans to `-100` in SFT labels so gradients only train assistant thoughts,
`<tool_call>` emissions, and final synthesis!

Registers:
- `sft_cyber_agent`  (multi-turn ReAct trajectories + no-tool negative examples + extra_jsonl_path)
- `dpo_cyber_agent`  (valid tool trajectory vs hallucinated/malformed/wrong-tool/spurious)
- `grpo_cyber_agent` (verifiable agentic tasks with `expected_tools`, `require_tool`, `task_type`)
"""
import base64
import json
import os
import random
import re

from . import register_dataset
from .base import BaseDatasetPreparer, DatasetOutput
from .cybersecurity import _load_cyber_tokenizer, _load_extra_jsonl, _CYBER_FACT_QA
from transformer_impl.agents.protocol import (
    TOOL_RESP_OPEN,
    TOOL_RESP_CLOSE,
    format_tool_call,
    format_tool_response,
)
from transformer_impl.agents.tools import build_default_cyber_registry, _CVE_DB, _MITRE_DB, _CWE_DB
from transformer_impl.agents.cve_store import CVEIndex


_RE_RESP_SPLIT = re.compile(
    r"(" + re.escape(TOOL_RESP_OPEN) + r".*?" + re.escape(TOOL_RESP_CLOSE) + r")",
    re.DOTALL,
)


def _tokenize_agent_trajectory(prompt: str, assistant_text: str, tokenizer, max_seq_len: int, add_eos: bool = True):
    """Segment-tokenize an agent trajectory, setting labels=-100 on prompt AND `<tool_response>` spans."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = tokenizer.pad_token_id

    p_ids = tokenizer.encode(prompt)
    if not p_ids:
        return None
    ids = list(p_ids)
    labels = [-100] * len(p_ids)

    segments = _RE_RESP_SPLIT.split(assistant_text)
    for seg in segments:
        if not seg:
            continue
        seg_ids = tokenizer.encode(seg)
        if not seg_ids:
            continue
        ids.extend(seg_ids)
        if seg.startswith(TOOL_RESP_OPEN) and seg.endswith(TOOL_RESP_CLOSE):
            # Environment observation: NEVER train the model to predict tool outputs!
            labels.extend([-100] * len(seg_ids))
        else:
            labels.extend(seg_ids)

    if add_eos and eos_id is not None:
        ids.append(eos_id)
        labels.append(eos_id)

    if len(ids) > max_seq_len:
        return None
    pad_n = max_seq_len - len(ids)
    return {
        "input_ids": ids + [pad_id] * pad_n,
        "labels": labels + [-100] * pad_n,
        "attention_mask": [1] * len(ids) + [0] * pad_n,
        "prompt_ids": p_ids,
    }


def _load_cve_pool(seed: int = 42, limit: int = 200) -> list[dict] | None:
    idx = CVEIndex()
    if not idx.exists():
        return None
    sample = idx.sample(n=limit, seed=seed, require_cwe_and_cvss=True)
    return sample if sample else None


def _gen_agent_scenario(rng: random.Random, idx: int = 0, cve_pool: list[dict] | None = None) -> dict:
    """Generate a real bilingual multi-turn cybersecurity trajectory using the live sandbox."""
    reg = build_default_cyber_registry()
    tools_hdr = "System: " + reg.format_system_prompt() + "\n"
    es = rng.random() < 0.45
    family = idx % 6

    # 1. CVE + CVSS triage (2 tool calls: lookup_cve -> compute_cvss)
    if family == 0:
        if cve_pool and rng.random() < 0.7:
            picked = rng.choice(cve_pool)
            cve_id = picked["cve_id"]
            r1 = picked
        else:
            cve_id = rng.choice(sorted(_CVE_DB.keys()))
            r1 = reg.execute("lookup_cve", {"cve_id": cve_id})
        vec = rng.choice([
            "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H",
            "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
            "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
        ])
        r2 = reg.execute("compute_cvss", {"vector": vec})
        label = r1.get("name") or r1.get("cwe") or "Vulnerability"
        short_sum = str(r1.get("summary") or "")[:220]
        q = (
            f"Investiga {cve_id} y calcula la puntuación CVSS v3.1 de {vec}."
            if es else
            f"Triage {cve_id} and compute the CVSS v3.1 Base Score for {vec}."
        )
        asst = (
            f"<think>Look up {cve_id} metadata first.</think>\n"
            f"{format_tool_call('lookup_cve', {'cve_id': cve_id})}\n"
            f"{format_tool_response('lookup_cve', r1)}\n"
            f"<think>Now compute exact CVSS v3.1 score for {vec}.</think>\n"
            f"{format_tool_call('compute_cvss', {'vector': vec})}\n"
            f"{format_tool_response('compute_cvss', r2)}\n"
            f"{cve_id} ({label}, {r1.get('cwe', '')}): {short_sum} "
            f"Mitigation: {r1.get('mitigation', '')} Vector score: \\boxed{{{r2['score']:.1f}}} ({r2['severity']})."
        )
        return {
            "prompt": f"{tools_hdr}User: {q}\nAssistant:\n",
            "response": asst,
            "reference": {
                "require_tool": True,
                "expected_tools": ["lookup_cve", "compute_cvss"],
                "task_type": "cvss",
                "vector": vec,
                "score": r2["score"],
                "severity": r2["severity"],
            },
        }

    # 2. SOC Base64 / PowerShell alert triage (decode_base64 -> lookup_mitre)
    if family == 1:
        cmd_str = rng.choice([
            "Write-Host 'Diagnostic check'",
            "Get-Process | Select-Object Name",
            "Invoke-WebRequest https://target.example.com/a",
        ])
        b64 = base64.b64encode(cmd_str.encode("utf-16le")).decode("ascii")
        tech = "T1059.001"
        r1 = reg.execute("decode_base64", {"payload": b64})
        r2 = reg.execute("lookup_mitre", {"technique_id": tech})
        q = (
            f"Decodifica este payload PowerShell Base64 y consulta la técnica {tech}: {b64}"
            if es else
            f"Decode this Base64 PowerShell payload and look up MITRE technique {tech}: {b64}"
        )
        asst = (
            f"<think>Safely decode the Base64 payload without executing it.</think>\n"
            f"{format_tool_call('decode_base64', {'payload': b64})}\n"
            f"{format_tool_response('decode_base64', r1)}\n"
            f"<think>Check MITRE ATT&CK metadata for {tech}.</think>\n"
            f"{format_tool_call('lookup_mitre', {'technique_id': tech})}\n"
            f"{format_tool_response('lookup_mitre', r2)}\n"
            f"Decoded ({r1['encoding']}): {r1['decoded']}. Technique: \\boxed{{{tech}}} ({r2['name']}, {r2['tactic']})."
        )
        return {
            "prompt": f"{tools_hdr}User: {q}\nAssistant:\n",
            "response": asst,
            "reference": {
                "require_tool": True,
                "expected_tools": ["decode_base64", "lookup_mitre"],
                "task_type": "mitre_cwe",
                "expected": tech,
            },
        }

    # 3. SIEM log investigation + CIDR inspection
    if family == 2:
        keyword, cidr = rng.choice([
            ("CVE-2021-44228", "198.51.100.42/24"),
            ("SSH_BRUTE_FORCE", "203.0.113.77/24"),
            ("SQLI_PROBE", "192.0.2.88/24"),
            ("SMBV1_SCAN", "198.51.100.130/25"),
        ])
        r1 = reg.execute("query_siem_logs", {"query": keyword})
        r2 = reg.execute("inspect_cidr", {"cidr": cidr})
        q = (
            f"Busca eventos de '{keyword}' en el SIEM e inspecciona la subred {cidr}."
            if es else
            f"Query SIEM logs for '{keyword}' and inspect the subnet {cidr}."
        )
        asst = (
            f"<think>Search the SIEM for '{keyword}'.</think>\n"
            f"{format_tool_call('query_siem_logs', {'query': keyword})}\n"
            f"{format_tool_response('query_siem_logs', r1)}\n"
            f"<think>Inspect the source CIDR block {cidr}.</think>\n"
            f"{format_tool_call('inspect_cidr', {'cidr': cidr})}\n"
            f"{format_tool_response('inspect_cidr', r2)}\n"
            f"Found {r1['count']} alert(s). Subnet {r2['cidr']} network address: \\boxed{{{r2['network']}}} "
            f"(broadcast {r2['broadcast']}, {r2['usable_hosts']} usable hosts)."
        )
        return {
            "prompt": f"{tools_hdr}User: {q}\nAssistant:\n",
            "response": asst,
            "reference": {
                "require_tool": True,
                "expected_tools": ["query_siem_logs", "inspect_cidr"],
                "task_type": "cidr",
                "expected": r2["network"],
            },
        }

    # 4. CWE analysis & defensive remediation
    if family == 3:
        cwe_id = rng.choice(sorted(_CWE_DB.keys()))
        r1 = reg.execute("lookup_cwe", {"cwe_id": cwe_id})
        q = (
            f"Consulta los detalles y la remediación defensiva de {cwe_id}."
            if es else
            f"Look up the details and defensive remediation for {cwe_id}."
        )
        asst = (
            f"<think>Query the CWE catalog for {cwe_id}.</think>\n"
            f"{format_tool_call('lookup_cwe', {'cwe_id': cwe_id})}\n"
            f"{format_tool_response('lookup_cwe', r1)}\n"
            f"Weakness: \\boxed{{{cwe_id}}} ({r1['name']}). Mitigation: {r1['mitigation']}"
        )
        return {
            "prompt": f"{tools_hdr}User: {q}\nAssistant:\n",
            "response": asst,
            "reference": {
                "require_tool": True,
                "expected_tools": ["lookup_cwe"],
                "task_type": "mitre_cwe",
                "expected": cwe_id,
            },
        }

    # 5. Sigma rule authoring + self-correction (invalid draft -> validate_sigma -> fixed rule -> validate_sigma)
    if family == 4:
        indicator = rng.choice(["EncodedCommand", "vssadmin", "urlcache"])
        bad_rule = f"title: Detect {indicator}\nlogsource:\n  category: process_creation"
        good_rule = (
            f"title: Detect {indicator}\n"
            f"logsource:\n  category: process_creation\n  product: windows\n"
            f"detection:\n  selection:\n    CommandLine|contains: '{indicator}'\n  condition: selection"
        )
        r1 = reg.execute("validate_sigma", {"rule_yaml": bad_rule})
        r2 = reg.execute("validate_sigma", {"rule_yaml": good_rule})
        q = (
            f"Crea y valida una regla Sigma YAML para detectar '{indicator}'."
            if es else
            f"Draft and validate a Sigma YAML detection rule for '{indicator}'."
        )
        asst = (
            f"<think>Validate initial Sigma draft.</think>\n"
            f"{format_tool_call('validate_sigma', {'rule_yaml': bad_rule})}\n"
            f"{format_tool_response('validate_sigma', r1)}\n"
            f"<think>Draft missed detection.condition; fix and re-validate.</think>\n"
            f"{format_tool_call('validate_sigma', {'rule_yaml': good_rule})}\n"
            f"{format_tool_response('validate_sigma', r2)}\n"
            f"Validated Sigma rule:\n```yaml\n{good_rule}\n```"
        )
        return {
            "prompt": f"{tools_hdr}User: {q}\nAssistant:\n",
            "response": asst,
            "reference": {
                "require_tool": True,
                "expected_tools": ["validate_sigma"],
                "task_type": "sigma",
                "expected": [indicator],
            },
        }

    # 6. No-tool negative scenario (direct conceptual answer, zero spurious tool calls)
    q_en, a_en, q_es, a_es = rng.choice(_CYBER_FACT_QA)
    return {
        "prompt": f"{tools_hdr}User: {q_es if es else q_en}\nAssistant:\n",
        "response": a_es if es else a_en,
        "reference": {"require_tool": False},
    }


@register_dataset("sft_cyber_agent")
class SFTCyberAgentPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 4000))
        max_test = int(cfg.get("max_test_chunks", 200))
        max_seq_len = int(cfg.get("max_seq_len", 768))
        extra_jsonl = cfg.get("extra_jsonl_path")

        tokenizer = _load_cyber_tokenizer(cfg)
        n_total = max_train + max_test
        raw_items: list[dict] = []

        if extra_jsonl:
            distilled = _load_extra_jsonl(extra_jsonl)
            for r in distilled:
                p = str(r.get("prompt") or "").strip()
                resp = str(r.get("response") or r.get("answer") or "").strip()
                if p and resp:
                    raw_items.append({"prompt": p, "response": resp, "reference": r.get("reference")})
            if distilled:
                print(f"    [sft_cyber_agent] loaded {len(distilled):,} distilled trajectories from {extra_jsonl}")

        cve_pool = _load_cve_pool(seed=seed, limit=200)
        for i in range(max(24, n_total - len(raw_items))):
            raw_items.append(_gen_agent_scenario(rng, i, cve_pool=cve_pool))

        rng.shuffle(raw_items)
        encoded = []
        for it in raw_items:
            enc = _tokenize_agent_trajectory(it["prompt"], it["response"], tokenizer, max_seq_len=max_seq_len)
            if enc is not None:
                enc["question"] = it["prompt"]
                enc["answer"] = it["response"]
                enc["reference"] = it.get("reference")
                encoded.append(enc)

        n_test = min(max_test, max(1, len(encoded) // 10))
        test_data = encoded[:n_test]
        train_data = encoded[n_test: n_test + max_train] or list(test_data)
        print(
            f"  [sft_cyber_agent] prepared train={len(train_data):,} test={len(test_data):,} "
            f"seq={max_seq_len} vocab={tokenizer.vocab_size}"
        )
        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            tokenizer=tokenizer,
        )


@register_dataset("dpo_cyber_agent")
class DPOCyberAgentPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 600))
        max_test = int(cfg.get("max_test_chunks", 60))
        max_seq_len = int(cfg.get("max_seq_len", 768))
        extra_jsonl = cfg.get("extra_jsonl_path")

        tokenizer = _load_cyber_tokenizer(cfg)
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        pairs: list[tuple[str, str, str]] = []
        if extra_jsonl:
            for r in _load_extra_jsonl(extra_jsonl):
                p = str(r.get("prompt") or "").strip()
                c = str(r.get("chosen") or "").strip()
                rj = str(r.get("rejected") or "").strip()
                if p and c and rj and c != rj:
                    pairs.append((p, c, rj))

        n_total = max_train + max_test
        cve_pool = _load_cve_pool(seed=seed, limit=150)
        for i in range(max(12, n_total - len(pairs))):
            sc = _gen_agent_scenario(rng, i, cve_pool=cve_pool)
            ref = sc["reference"]
            mode = i % 3
            if not ref.get("require_tool", True):
                rejected = (
                    f"{format_tool_call('query_siem_logs', {'query': 'everything'})}\n"
                    "Calling unnecessary tools instead of answering directly."
                )
            elif mode == 0:
                rejected = "<tool_call>{bad json name: unknown_tool</tool_call>\nI guessed the score is 5.0."
            elif mode == 1:
                rejected = f"{format_tool_call('exec_shell_cmd', {'cmd': 'rm -rf /'})}\nCannot complete safely."
            else:
                rejected = "I will skip tool verification and guess the CVE severity is LOW without checking."
            pairs.append((sc["prompt"], sc["response"], rejected))

        rng.shuffle(pairs)

        def _pad(ids: list[int]) -> list[int]:
            ids = ids[:max_seq_len]
            return ids + [pad_id] * (max_seq_len - len(ids))

        encoded = []
        for prompt, chosen, rejected in pairs:
            p_ids = tokenizer.encode(prompt)
            c_ids = tokenizer.encode(chosen) + ([eos_id] if eos_id is not None else [])
            r_ids = tokenizer.encode(rejected) + ([eos_id] if eos_id is not None else [])
            if not p_ids or not c_ids or not r_ids:
                continue
            if len(p_ids) + len(c_ids) > max_seq_len or len(p_ids) + len(r_ids) > max_seq_len:
                continue
            encoded.append({
                "prompt": _pad(p_ids),
                "chosen": _pad(p_ids + c_ids),
                "rejected": _pad(p_ids + r_ids),
            })

        n_test = min(max_test, max(1, len(encoded) // 5))
        test_data = encoded[:n_test]
        train_data = encoded[n_test: n_test + max_train] or list(test_data)
        print(
            f"  [dpo_cyber_agent] prepared train={len(train_data):,} test={len(test_data):,} vocab={tokenizer.vocab_size}"
        )
        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=pad_id,
            tokenizer=tokenizer,
        )


@register_dataset("grpo_cyber_agent")
class GRPOCyberAgentPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 300))
        max_test = int(cfg.get("max_test_chunks", 30))
        max_seq_len = int(cfg.get("max_seq_len", 768))

        tokenizer = _load_cyber_tokenizer(cfg)
        n_total = max_train + max_test
        cve_pool = _load_cve_pool(seed=seed, limit=150)
        encoded = []
        for i in range(n_total):
            sc = _gen_agent_scenario(rng, i, cve_pool=cve_pool)
            enc = _tokenize_agent_trajectory(sc["prompt"], sc["response"], tokenizer, max_seq_len=max_seq_len)
            if enc is not None:
                enc["text"] = enc["input_ids"]
                enc["question"] = sc["prompt"]
                enc["answer"] = sc["response"]
                enc["reference"] = sc["reference"]
                encoded.append(enc)

        rng.shuffle(encoded)
        n_test = min(max_test, max(1, len(encoded) // 5))
        test_data = encoded[:n_test]
        train_data = encoded[n_test: n_test + max_train] or list(test_data)
        print(
            f"  [grpo_cyber_agent] prepared train={len(train_data):,} test={len(test_data):,} vocab={tokenizer.vocab_size}"
        )
        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            tokenizer=tokenizer,
        )
