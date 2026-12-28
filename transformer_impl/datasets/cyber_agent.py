"""Bilingual (EN+ES) Multi-Turn Agentic Cybersecurity Datasets (`cyber_agent`).

Executes the real read-only defensive sandbox (`build_default_cyber_registry()`) so every
`<tool_response>...</tool_response>` matches actual tool output 100%, and masks ALL
`<tool_response>` spans to `-100` in SFT labels so gradients only train assistant thoughts,
`<tool_call>` emissions, and final synthesis!

Includes:
- High-diversity procedural scenarios (random CVSS v3.1 vectors, random CIDR subnets,
  multiple Base64 commands, Sigma indicators, CWEs, and 280K SQLite CVE index sampling).
- Automatic 40% `sft_cybersec` replay in `sft_cyber_agent` when the cached raw file exists
  in `cache_dir` (prevents catastrophic forgetting during agent specialization).
- Distinct train/test RNG seeds so Eval Loss tracks real generalization.

Registers:
- `sft_cyber_agent`  (multi-turn ReAct trajectories + no-tool negative examples + 40% SFT replay + extra_jsonl_path)
- `dpo_cyber_agent`  (valid tool trajectory vs calibrated hard negatives)
- `grpo_cyber_agent` (verifiable agentic tasks with `expected_tools`, `require_tool`, `task_type`)
"""
import base64
import glob
import os
import random
import re
import torch

from . import register_dataset
from .base import BaseDatasetPreparer, DatasetOutput
from .cybersecurity import _load_cyber_tokenizer, _load_extra_jsonl, _CYBER_FACT_QA
from transformer_impl.agents.protocol import (
    TOOL_RESP_OPEN,
    TOOL_RESP_CLOSE,
    format_tool_call,
    format_tool_response,
)
from transformer_impl.agents.tools import build_default_cyber_registry, _CVE_DB, _CWE_DB
from transformer_impl.agents.cve_store import CVEIndex


_RE_RESP_SPLIT = re.compile(
    r"(" + re.escape(TOOL_RESP_OPEN) + r".*?" + re.escape(TOOL_RESP_CLOSE) + r")",
    re.DOTALL,
)

_PS_DIAG_CMDS = [
    "Write-Host 'Diagnostic check'",
    "Get-Process | Select-Object Name",
    "Get-Service | Where-Object {$_.Status -eq 'Running'}",
    "Get-NetTCPConnection -State Listen",
    "Get-EventLog -LogName Security -Newest 5",
    "whoami /priv",
    "ipconfig /all",
    "Get-ScheduledTask | Select-Object TaskName",
    "Get-ChildItem C:\\Windows\\Temp",
    "Invoke-WebRequest https://target.example.com/health",
]

_SIGMA_INDICATORS = [
    ("EncodedCommand", "CommandLine|contains", "Suspicious Encoded PowerShell"),
    ("vssadmin", "Image|endswith", "Shadow Copy Deletion Attempt"),
    ("urlcache", "CommandLine|contains", "Certutil URL Cache Download"),
    ("whoami", "Image|endswith", "Potential Whoami Discovery"),
    ("mimikatz", "CommandLine|contains", "Credential Dumper String"),
    ("lsass", "TargetImage|endswith", "LSASS Memory Access"),
    ("rundll32", "Image|endswith", "Suspicious Rundll32 Execution"),
    ("mshta", "Image|endswith", "Mshta Proxy Execution"),
    ("regsvr32", "Image|endswith", "Regsvr32 Script Execution"),
]

_SIEM_KEYWORDS = [
    "CVE-2021-44228",
    "SSH_BRUTE_FORCE",
    "SQLI_PROBE",
    "SMBV1_SCAN",
    "SSRF_METADATA",
    "powershell.exe",
    "vssadmin.exe",
]


def _random_cvss_vector(rng: random.Random) -> str:
    av = rng.choice(["N", "A", "L", "P"])
    ac = rng.choice(["L", "H"])
    pr = rng.choice(["N", "L", "H"])
    ui = rng.choice(["N", "R"])
    s = rng.choice(["U", "C"])
    c = rng.choice(["N", "L", "H"])
    i = rng.choice(["N", "L", "H"])
    a = rng.choice(["N", "L", "H"])
    return f"CVSS:3.1/AV:{av}/AC:{ac}/PR:{pr}/UI:{ui}/S:{s}/C:{c}/I:{i}/A:{a}"


def _random_cidr(rng: random.Random) -> str:
    prefix = rng.choice([24, 25, 26, 27, 28, 29, 30])
    base_net = rng.choice([
        (198, 51, 100),
        (203, 0, 113),
        (192, 0, 2),
        (10, rng.randint(0, 200), rng.randint(0, 254)),
        (172, rng.randint(16, 31), rng.randint(0, 254)),
        (192, 168, rng.randint(0, 254)),
    ])
    return f"{base_net[0]}.{base_net[1]}.{base_net[2]}.{rng.randint(1, 254)}/{prefix}"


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


def _load_cve_pool(seed: int = 42, limit: int = 600) -> list[dict] | None:
    idx = CVEIndex()
    if not idx.exists():
        return None
    sample = idx.sample(n=limit, seed=seed, require_cwe_and_cvss=True)
    return sample if sample else None


def _load_sft_replay_items(cache_dir: str, max_items: int, rng: random.Random) -> list[dict]:
    """Load diverse general cybersecurity SFT items from cached raw file for anti-forgetting replay."""
    if max_items <= 0 or not cache_dir or not os.path.isdir(cache_dir):
        return []
    candidates = sorted(glob.glob(os.path.join(cache_dir, "sft_cybersec_raw_*.pt")))
    if not candidates:
        return []
    try:
        cached = torch.load(candidates[-1], weights_only=False)
        pool = list(cached.get("items", []))
        rng.shuffle(pool)
        out = []
        for it in pool[:max_items]:
            p = str(it.get("prompt") or "").strip()
            r = str(it.get("response") or "").strip()
            if p and r:
                out.append({"prompt": p, "response": r, "reference": it.get("reference")})
        return out
    except Exception:
        return []


def _gen_agent_scenario(rng: random.Random, idx: int = 0, cve_pool: list[dict] | None = None) -> dict:
    """Generate a diverse bilingual multi-turn cybersecurity trajectory using the live sandbox."""
    reg = build_default_cyber_registry()
    tools_hdr = "System: " + reg.format_system_prompt() + "\n"
    es = rng.random() < 0.45
    family = idx % 6

    # 1. CVE + CVSS triage (2 tool calls: lookup_cve -> compute_cvss with random valid vector)
    if family == 0:
        if cve_pool and rng.random() < 0.75:
            picked = rng.choice(cve_pool)
            cve_id = picked["cve_id"]
            r1 = picked
        else:
            cve_id = rng.choice(sorted(_CVE_DB.keys()))
            r1 = reg.execute("lookup_cve", {"cve_id": cve_id})
        vec = _random_cvss_vector(rng)
        r2 = reg.execute("compute_cvss", {"vector": vec})
        label = r1.get("name") or r1.get("cwe") or "Vulnerability"
        short_sum = str(r1.get("summary") or "")[:200]
        if es:
            q = rng.choice([
                f"Investiga {cve_id} y calcula la puntuación CVSS v3.1 de {vec}.",
                f"Analiza la vulnerabilidad {cve_id} y obtén la severidad CVSS v3.1 para {vec}.",
                f"Realiza un triaje de {cve_id} y evalúa el vector {vec}.",
            ])
        else:
            q = rng.choice([
                f"Triage {cve_id} and compute the CVSS v3.1 Base Score for {vec}.",
                f"Look up {cve_id} and calculate the CVSS v3.1 severity of {vec}.",
                f"Analyze {cve_id} and score the vector {vec} using CVSS v3.1.",
            ])
        asst = (
            f"<think>Look up {cve_id} metadata first, then score {vec}.</think>\n"
            f"{format_tool_call('lookup_cve', {'cve_id': cve_id})}\n"
            f"{format_tool_response('lookup_cve', r1)}\n"
            f"<think>Compute exact CVSS v3.1 score for {vec}.</think>\n"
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
        cmd_str = rng.choice(_PS_DIAG_CMDS)
        enc_mode = "utf-16le" if rng.random() < 0.7 else "utf-8"
        b64 = base64.b64encode(cmd_str.encode(enc_mode)).decode("ascii")
        tech = rng.choice(["T1059.001", "T1053.005", "T1071", "T1105", "T1003"])
        r1 = reg.execute("decode_base64", {"payload": b64})
        r2 = reg.execute("lookup_mitre", {"technique_id": tech})
        if es:
            q = rng.choice([
                f"Decodifica este payload Base64 y consulta la técnica MITRE {tech}: {b64}",
                f"Analiza de forma segura la cadena Base64 {b64} y describe {tech}.",
            ])
        else:
            q = rng.choice([
                f"Decode this Base64 payload safely and look up MITRE technique {tech}: {b64}",
                f"Triage the encoded string {b64} and explain ATT&CK {tech}.",
            ])
        asst = (
            f"<think>Decode the Base64 string safely without executing it.</think>\n"
            f"{format_tool_call('decode_base64', {'payload': b64})}\n"
            f"{format_tool_response('decode_base64', r1)}\n"
            f"<think>Look up MITRE ATT&CK technique {tech}.</think>\n"
            f"{format_tool_call('lookup_mitre', {'technique_id': tech})}\n"
            f"{format_tool_response('lookup_mitre', r2)}\n"
            f"Decoded ({r1['encoding']}): {r1['decoded']}. Technique: \\boxed{{{tech}}} ({r2.get('name', '')}, {r2.get('tactic', '')})."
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

    # 3. SIEM log investigation + randomized CIDR inspection
    if family == 2:
        keyword = rng.choice(_SIEM_KEYWORDS)
        cidr = _random_cidr(rng)
        q_kind = rng.choice(["network", "broadcast", "usable_hosts"])
        r1 = reg.execute("query_siem_logs", {"query": keyword})
        r2 = reg.execute("inspect_cidr", {"cidr": cidr})
        expected_val = str(r2[q_kind])
        if es:
            kind_lbl = {"network": "dirección de red", "broadcast": "dirección de broadcast", "usable_hosts": "hosts utilizables"}[q_kind]
            q = f"Busca '{keyword}' en el SIEM y calcula la {kind_lbl} de {cidr}."
        else:
            kind_lbl = {"network": "network address", "broadcast": "broadcast address", "usable_hosts": "usable host count"}[q_kind]
            q = f"Query SIEM logs for '{keyword}' and find the {kind_lbl} of {cidr}."
        asst = (
            f"<think>Search SIEM telemetry for '{keyword}'.</think>\n"
            f"{format_tool_call('query_siem_logs', {'query': keyword})}\n"
            f"{format_tool_response('query_siem_logs', r1)}\n"
            f"<think>Inspect subnet {cidr} to answer the CIDR query.</think>\n"
            f"{format_tool_call('inspect_cidr', {'cidr': cidr})}\n"
            f"{format_tool_response('inspect_cidr', r2)}\n"
            f"Found {r1['count']} alert(s). For {r2['cidr']}, {q_kind}: \\boxed{{{expected_val}}} "
            f"(netmask {r2['netmask']}, broadcast {r2['broadcast']})."
        )
        return {
            "prompt": f"{tools_hdr}User: {q}\nAssistant:\n",
            "response": asst,
            "reference": {
                "require_tool": True,
                "expected_tools": ["query_siem_logs", "inspect_cidr"],
                "task_type": "cidr",
                "expected": expected_val,
            },
        }

    # 4. CWE analysis & defensive remediation
    if family == 3:
        cwe_id = rng.choice(sorted(_CWE_DB.keys()))
        r1 = reg.execute("lookup_cwe", {"cwe_id": cwe_id})
        if es:
            q = rng.choice([
                f"Consulta los detalles y la remediación defensiva de {cwe_id}.",
                f"¿En qué consiste {cwe_id} y cómo se corrige?",
            ])
        else:
            q = rng.choice([
                f"Look up the details and defensive remediation for {cwe_id}.",
                f"Explain weakness {cwe_id} and how defenders mitigate it.",
            ])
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

    # 5. Sigma rule authoring + self-correction
    if family == 4:
        indicator, field, title = rng.choice(_SIGMA_INDICATORS)
        bad_rule = f"title: {title}\nlogsource:\n  category: process_creation"
        good_rule = (
            f"title: {title}\n"
            f"logsource:\n  category: process_creation\n  product: windows\n"
            f"detection:\n  selection:\n    {field}: '{indicator}'\n  condition: selection"
        )
        r1 = reg.execute("validate_sigma", {"rule_yaml": bad_rule})
        r2 = reg.execute("validate_sigma", {"rule_yaml": good_rule})
        q = (
            f"Crea y valida una regla Sigma YAML para detectar '{indicator}'."
            if es else
            f"Draft and validate a Sigma YAML detection rule for '{indicator}'."
        )
        asst = (
            f"<think>Validate initial Sigma draft for '{indicator}'.</think>\n"
            f"{format_tool_call('validate_sigma', {'rule_yaml': bad_rule})}\n"
            f"{format_tool_response('validate_sigma', r1)}\n"
            f"<think>Draft lacked detection.condition; add it and re-validate.</think>\n"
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
        train_rng = random.Random(seed)
        test_rng = random.Random(seed + 100003)
        max_train = int(cfg.get("max_train_chunks", 4000))
        max_test = int(cfg.get("max_test_chunks", 200))
        max_seq_len = int(cfg.get("max_seq_len", 768))
        cache_dir = cfg.get("cache_dir", "./data")
        offline_only = bool(cfg.get("offline_only", False))
        extra_jsonl = cfg.get("extra_jsonl_path")

        tokenizer = _load_cyber_tokenizer(cfg)
        train_raw: list[dict] = []
        test_raw: list[dict] = []

        if extra_jsonl:
            distilled = _load_extra_jsonl(extra_jsonl)
            for r in distilled:
                p = str(r.get("prompt") or "").strip()
                resp = str(r.get("response") or r.get("answer") or "").strip()
                if p and resp:
                    train_raw.append({"prompt": p, "response": resp, "reference": r.get("reference")})
            if distilled:
                print(f"    [sft_cyber_agent] loaded {len(distilled):,} distilled trajectories from {extra_jsonl}")

        # 40% general cybersecurity SFT replay to prevent catastrophic forgetting
        replay_items: list[dict] = []
        if not offline_only:
            replay_cap = int(max_train * 0.40)
            replay_items = _load_sft_replay_items(cache_dir, replay_cap, train_rng)
            if replay_items:
                print(f"    [sft_cyber_agent] added {len(replay_items):,} anti-forgetting SFT replay items")
                train_raw.extend(replay_items)

        cve_pool_train = _load_cve_pool(seed=seed, limit=600)
        cve_pool_test = _load_cve_pool(seed=seed + 777, limit=150)

        n_agent_train = max(24, max_train - len(train_raw))
        for i in range(n_agent_train):
            train_raw.append(_gen_agent_scenario(train_rng, i, cve_pool=cve_pool_train))
        for i in range(max(12, max_test)):
            test_raw.append(_gen_agent_scenario(test_rng, i, cve_pool=cve_pool_test))

        train_rng.shuffle(train_raw)
        test_rng.shuffle(test_raw)

        def _encode_list(items, limit):
            out = []
            for it in items:
                enc = _tokenize_agent_trajectory(it["prompt"], it["response"], tokenizer, max_seq_len=max_seq_len)
                if enc is not None:
                    enc["question"] = it["prompt"]
                    enc["answer"] = it["response"]
                    enc["reference"] = it.get("reference")
                    out.append(enc)
                    if len(out) >= limit:
                        break
            return out

        train_data = _encode_list(train_raw, max_train)
        test_data = _encode_list(test_raw, max_test)
        if not test_data and train_data:
            test_data = list(train_data[: min(16, len(train_data))])
        print(
            f"  [sft_cyber_agent] prepared train={len(train_data):,} (replay={len(replay_items):,}) "
            f"test={len(test_data):,} seq={max_seq_len} vocab={tokenizer.vocab_size}"
        )
        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            tokenizer=tokenizer,
        )


def _make_hard_negative(sc: dict, rng: random.Random) -> str:
    """Create plausible, calibrated negative responses so DPO learns boundaries without logit explosion."""
    ref = sc["reference"]
    if not ref.get("require_tool", True):
        return (
            f"<think>Let me query the SIEM unnecessarily.</think>\n"
            f"{format_tool_call('query_siem_logs', {'query': 'security'})}\n"
            f"{sc['response']}"
        )
    tt = ref.get("task_type", "")
    mode = rng.randint(0, 3)
    if mode == 0 and tt == "cvss":
        fake = round(max(0.0, min(10.0, float(ref.get("score", 5.0)) + rng.choice([-1.8, -1.2, 1.3, 1.7]))), 1)
        return f"<think>Estimate score directly without tool.</think>\nThe CVSS v3.1 score is \\boxed{{{fake:.1f}}}."
    if mode == 1:
        wrong_tool = rng.choice(["lookup_cwe", "query_siem_logs", "inspect_cidr"])
        return (
            f"<think>Call an unrelated tool.</think>\n"
            f"{format_tool_call(wrong_tool, {'query': 'unknown'})}\n"
            "Unable to verify the requested security details."
        )
    if mode == 2:
        return "<tool_call>{name: lookup_cve, bad_json}</tool_call>\nI guessed the result without valid JSON."
    return (
        f"{format_tool_call('exec_shell_cmd', {'cmd': 'nmap -sS target'})}\n"
        "Attempting an unauthorized active command instead of using read-only tools."
    )


@register_dataset("dpo_cyber_agent")
class DPOCyberAgentPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        train_rng = random.Random(seed)
        test_rng = random.Random(seed + 200003)
        max_train = int(cfg.get("max_train_chunks", 600))
        max_test = int(cfg.get("max_test_chunks", 60))
        max_seq_len = int(cfg.get("max_seq_len", 768))
        extra_jsonl = cfg.get("extra_jsonl_path")

        tokenizer = _load_cyber_tokenizer(cfg)
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        train_pairs: list[tuple[str, str, str]] = []
        test_pairs: list[tuple[str, str, str]] = []
        if extra_jsonl:
            for r in _load_extra_jsonl(extra_jsonl):
                p = str(r.get("prompt") or "").strip()
                c = str(r.get("chosen") or "").strip()
                rj = str(r.get("rejected") or "").strip()
                if p and c and rj and c != rj:
                    train_pairs.append((p, c, rj))

        cve_pool_train = _load_cve_pool(seed=seed, limit=400)
        cve_pool_test = _load_cve_pool(seed=seed + 888, limit=100)

        for i in range(max(12, max_train - len(train_pairs))):
            sc = _gen_agent_scenario(train_rng, i, cve_pool=cve_pool_train)
            train_pairs.append((sc["prompt"], sc["response"], _make_hard_negative(sc, train_rng)))
        for i in range(max(8, max_test)):
            sc = _gen_agent_scenario(test_rng, i, cve_pool=cve_pool_test)
            test_pairs.append((sc["prompt"], sc["response"], _make_hard_negative(sc, test_rng)))

        train_rng.shuffle(train_pairs)
        test_rng.shuffle(test_pairs)

        def _pad(ids: list[int]) -> list[int]:
            ids = ids[:max_seq_len]
            return ids + [pad_id] * (max_seq_len - len(ids))

        def _encode_pairs(pairs, limit):
            out = []
            for prompt, chosen, rejected in pairs:
                p_ids = tokenizer.encode(prompt)
                c_ids = tokenizer.encode(chosen) + ([eos_id] if eos_id is not None else [])
                r_ids = tokenizer.encode(rejected) + ([eos_id] if eos_id is not None else [])
                if not p_ids or not c_ids or not r_ids:
                    continue
                if len(p_ids) + len(c_ids) > max_seq_len or len(p_ids) + len(r_ids) > max_seq_len:
                    continue
                out.append({
                    "prompt": _pad(p_ids),
                    "chosen": _pad(p_ids + c_ids),
                    "rejected": _pad(p_ids + r_ids),
                })
                if len(out) >= limit:
                    break
            return out

        train_data = _encode_pairs(train_pairs, max_train)
        test_data = _encode_pairs(test_pairs, max_test)
        if not test_data and train_data:
            test_data = list(train_data[: min(16, len(train_data))])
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
        train_rng = random.Random(seed)
        test_rng = random.Random(seed + 300003)
        max_train = int(cfg.get("max_train_chunks", 300))
        max_test = int(cfg.get("max_test_chunks", 30))
        max_seq_len = int(cfg.get("max_seq_len", 768))

        tokenizer = _load_cyber_tokenizer(cfg)
        cve_pool_train = _load_cve_pool(seed=seed, limit=400)
        cve_pool_test = _load_cve_pool(seed=seed + 999, limit=100)

        def _build(rng, count, pool):
            out = []
            for i in range(count * 2):
                sc = _gen_agent_scenario(rng, i, cve_pool=pool)
                enc = _tokenize_agent_trajectory(sc["prompt"], sc["response"], tokenizer, max_seq_len=max_seq_len)
                if enc is not None:
                    enc["text"] = enc["input_ids"]
                    enc["question"] = sc["prompt"]
                    enc["answer"] = sc["response"]
                    enc["reference"] = sc["reference"]
                    out.append(enc)
                    if len(out) >= count:
                        break
            return out

        train_data = _build(train_rng, max_train, cve_pool_train)
        test_data = _build(test_rng, max_test, cve_pool_test)
        if not test_data and train_data:
            test_data = list(train_data[: min(12, len(train_data))])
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
