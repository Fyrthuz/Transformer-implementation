#!/usr/bin/env python3
"""Comprehensive Cybersecurity + Agentic Benchmark & Bilingual (EN+ES) Live Tool Demo Suite.

Compares one or more checkpoints side-by-side on:
- `cyber_verifiable` (offline deterministic CVSS v3.1, CIDR, IOC, CWE/MITRE, Sigma, YARA)
- `cyber_agent`      (offline multi-turn tool calling evaluated with AgentTrajectoryVerifier)
- `mmlu_security`    (cais/mmlu computer_security multiple-choice)
- `secqa`            (zefang-liu/secqa multiple-choice)

And optionally runs 8 real bilingual (EN+ES) interactive tool-calling demos via AgentLoop
against the 8-tool defensive sandbox (including the 280K local SQLite CVE index).
"""
import argparse
import base64
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformer_impl.config import config_from_yaml
from transformer_impl.model import Transformer
from transformer_impl.datasets.tokenizer import BPETokenizer
from transformer_impl.eval import BenchmarkEvaluator
from transformer_impl.agents import AgentLoop, build_default_cyber_registry
from transformer_impl.utils.checkpointing import load_checkpoint_with_adaptation


def _build_bilingual_demos() -> list[dict]:
    ps_b64 = base64.b64encode("Write-Host 'SOC diagnostic'".encode("utf-16le")).decode("ascii")
    return [
        {
            "label": "1. EN CVE + CVSS Triage (Log4Shell)",
            "use_tools": True,
            "prompt": "Triage CVE-2021-44228 and compute the CVSS v3.1 Base Score for CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H.",
        },
        {
            "label": "2. ES CVE + CVSS Triage (Citrix Bleed)",
            "use_tools": True,
            "prompt": "Investiga CVE-2023-4966 y calcula la puntuación CVSS v3.1 de CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H.",
        },
        {
            "label": "3. ES Base64 PowerShell + MITRE SOC Triage",
            "use_tools": True,
            "prompt": f"Decodifica este payload PowerShell Base64 y consulta la técnica T1059.001: {ps_b64}",
        },
        {
            "label": "4. EN SIEM Log + CIDR Investigation",
            "use_tools": True,
            "prompt": "Query SIEM logs for 'SSH_BRUTE_FORCE' and inspect the subnet 203.0.113.77/24.",
        },
        {
            "label": "5. ES CWE Defensive Remediation",
            "use_tools": True,
            "prompt": "Consulta los detalles y la remediación defensiva de CWE-89.",
        },
        {
            "label": "6. EN Sigma YAML Authoring & Self-Validation",
            "use_tools": True,
            "prompt": "Draft and validate a Sigma YAML detection rule for 'EncodedCommand'.",
        },
        {
            "label": "7. ES Direct Conceptual QA (No-Tool)",
            "use_tools": True,
            "prompt": "¿Qué es el principio de mínimo privilegio?",
        },
        {
            "label": "8. EN Direct Defensive QA (No-Tool)",
            "use_tools": True,
            "prompt": "What are the essential HTTP security headers?",
        },
    ]


def _parse_checkpoint_arg(raw: str) -> tuple[str, str]:
    if "=" in raw:
        label, path = raw.split("=", 1)
        return label.strip(), path.strip()
    base = os.path.basename(os.path.dirname(os.path.dirname(raw))) or os.path.basename(raw)
    return base, raw.strip()


def _format_metric(val) -> str:
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def run_demos(model, tokenizer, device, max_new_tokens: int = 160, max_turns: int = 4) -> list[dict]:
    reg = build_default_cyber_registry()
    tools_hdr = "System: " + reg.format_system_prompt() + "\n"
    loop = AgentLoop(
        model, tokenizer, registry=reg, device=device,
        max_turns=max_turns, max_new_tokens_per_turn=max_new_tokens,
    )
    demos = _build_bilingual_demos()
    out_records = []
    print(f"\n{'='*72}")
    print("  LIVE BILINGUAL (EN+ES) AGENT & TOOL-CALLING DEMOS")
    print(f"{'='*72}")
    for d in demos:
        prompt = f"{tools_hdr}User: {d['prompt']}\nAssistant:\n" if d["use_tools"] else f"User: {d['prompt']}\nAssistant:\n"
        t0 = time.perf_counter()
        trace = loop.run(prompt, temperature=0.0)
        dt = time.perf_counter() - t0
        called = [tc["name"] for tc in trace.tool_calls]
        print(f"\n--- {d['label']} ({trace.num_turns} turn(s), tools={called}, {dt:.2f}s) ---")
        print(f"Prompt : {d['prompt']}")
        print(f"Trace  :\n{trace.full_text[:900]}")
        out_records.append({
            "label": d["label"],
            "prompt": d["prompt"],
            "turns": trace.num_turns,
            "tools_called": called,
            "tool_results": trace.tool_results,
            "full_text": trace.full_text,
            "final_answer": trace.final_answer,
            "elapsed_s": round(dt, 3),
        })
    print(f"\n{'='*72}\n")
    return out_records


def main():
    parser = argparse.ArgumentParser(description="CyberSec + Agentic Benchmark & EN+ES Live Tool Demo Suite")
    parser.add_argument("-c", "--config", default="configs/cybersec_140m_agent_sft.yaml")
    parser.add_argument("--tokenizer", default="data/chatgpt_bilingual_v32000_bpe.json")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="One or more label=path checkpoints")
    parser.add_argument("--tasks", default="cyber_verifiable,cyber_agent,mmlu_security,secqa")
    parser.add_argument("--limit", type=int, default=50, help="Examples per task (default: 50)")
    parser.add_argument("--agent-limit", type=int, default=24, help="Examples for cyber_agent (default: 24)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--run-demos", action="store_true", help="Run 8 live EN+ES tool-calling demos on the LAST checkpoint")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--out-json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    cfg = config_from_yaml(args.config)
    tokenizer = BPETokenizer(path=args.tokenizer, split_digits=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    ckpts = [_parse_checkpoint_arg(c) for c in args.checkpoints]

    print(f"\n{'='*72}")
    print(f"  CyberSec + Agentic Benchmark Suite (device={device}, vocab={tokenizer.vocab_size})")
    print(f"  Tasks: {', '.join(tasks)}")
    print(f"{'='*72}")

    all_results: dict[str, dict] = {}
    last_model = None
    last_label = None

    for label, path in ckpts:
        if not os.path.exists(path):
            print(f"  [SKIP] {label}: checkpoint not found at {path}")
            continue
        print(f"\n>>> Evaluating [{label}] ({path})")
        model = Transformer(cfg, tokenizer.vocab_size).to(device)
        load_checkpoint_with_adaptation(path, model, device)
        model.eval()
        ev = BenchmarkEvaluator(model, tokenizer, device=device)

        model_res: dict[str, dict] = {}
        for task in tasks:
            lim = args.agent_limit if task == "cyber_agent" else args.limit
            t0 = time.perf_counter()
            try:
                res = ev.run_task(task, limit=lim, max_new_tokens=args.max_new_tokens)
                dt = time.perf_counter() - t0
                res["elapsed_s"] = round(dt, 2)
                model_res[task] = res
                summary = ", ".join(f"{k}={_format_metric(v)}" for k, v in res.items() if k != "num_examples")
                print(f"  {task:<18s} (n={int(res.get('num_examples', lim)):>3d}): {summary}")
            except Exception as exc:
                print(f"  {task:<18s}: ERROR ({type(exc).__name__}: {exc})")
                model_res[task] = {"error": str(exc)}
        all_results[label] = model_res
        last_model = model
        last_label = label

    # Print side-by-side summary table
    if len(all_results) >= 2:
        print(f"\n{'='*72}")
        print("  SIDE-BY-SIDE COMPARISON")
        print(f"{'='*72}")
        labels = list(all_results.keys())
        header = f"  {'Metric':<28s}" + "".join(f" | {lb[:18]:>18s}" for lb in labels)
        print(header)
        print("  " + "-" * (len(header) - 2))
        metric_rows = [
            ("cyber_verifiable", "pass@1"),
            ("cyber_verifiable", "mean_score"),
            ("cyber_verifiable", "score_cvss"),
            ("cyber_verifiable", "score_cidr"),
            ("cyber_verifiable", "score_ioc"),
            ("cyber_verifiable", "score_mitre_cwe"),
            ("cyber_verifiable", "score_sigma"),
            ("cyber_verifiable", "score_yara"),
            ("cyber_agent", "pass@1"),
            ("cyber_agent", "mean_score"),
            ("cyber_agent", "tool_valid_rate"),
            ("cyber_agent", "avg_tool_calls"),
            ("mmlu_security", "accuracy"),
            ("secqa", "accuracy"),
        ]
        for task, key in metric_rows:
            if task not in tasks:
                continue
            row_str = f"  {f'{task}.{key}':<28s}"
            for lb in labels:
                val = all_results[lb].get(task, {}).get(key)
                row_str += f" | {_format_metric(val) if val is not None else 'n/a':>18s}"
            print(row_str)
        print(f"{'='*72}")

    demos_out = None
    if args.run_demos and last_model is not None:
        print(f"\nRunning live EN+ES demos on [{last_label}]...")
        demos_out = run_demos(last_model, tokenizer, device=device, max_new_tokens=max(160, args.max_new_tokens))

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"benchmarks": all_results, "demos": demos_out, "demo_model": last_label}, f, indent=2, ensure_ascii=False)
        print(f"\nSaved full evaluation report -> {args.out_json}\n")


if __name__ == "__main__":
    main()
