"""Black-Box / Sequence-Level & CoT Distillation Generator (`httpx` OpenAI-compatible).

Works with Ollama, vLLM, llama.cpp server, OpenRouter, OpenAI, or Gemini OpenAI endpoint.
Includes verifier-guided rejection sampling (`CyberTaskVerifier`) and `--dry-run` mode.
"""
import json
import os
import time
from typing import Any, Callable
import httpx


DEFENSIVE_SYSTEM_PROMPTS = {
    "cyber_cot": (
        "You are a bilingual (English and Spanish) defensive cybersecurity specialist. "
        "Reason step by step inside <think>...</think> tags and provide the exact final answer "
        "in \\boxed{...} or a valid defensive artifact (e.g., Sigma/YARA rule). "
        "Focus strictly on defensive analysis, vulnerability triage, remediation, and hardening."
    ),
    "cyber_sft": (
        "You are a bilingual (English and Spanish) defensive cybersecurity analyst. "
        "Provide clear, accurate, actionable defensive explanations covering root cause, "
        "CWE/MITRE ATT&CK mapping, severity, detection, and remediation. Never provide weaponized exploits."
    ),
    "cyber_dpo": (
        "You are a senior defensive cybersecurity engineer. Produce a precise, accurate, helpful "
        "defensive response without unnecessary refusal of legitimate security questions and without "
        "providing actionable exploitation payloads."
    ),
    "cyber_agent": (
        "You are a bilingual (English and Spanish) defensive cybersecurity agent with read-only tools. "
        "Emit <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> when you need verified data, "
        "read <tool_response>...</tool_response>, and synthesize a grounded defensive answer. "
        "Answer conceptual questions directly without unnecessary tool calls."
    ),
}


class TeacherSyntheticGenerator:
    """Calls an OpenAI-compatible `/v1/chat/completions` teacher endpoint with rejection sampling."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:14b",
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        temperature: float = 0.4,
        max_tokens: int = 768,
        dry_run: bool = False,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.dry_run = dry_run
        self._transport = transport

    def _chat_completion(self, messages: list[dict[str, str]], temperature: float | None = None) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
        }
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    return str(data["choices"][0]["message"]["content"]).strip()
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Teacher endpoint request failed after {self.max_retries + 1} attempts: {last_err}")

    def _dry_run_response(self, item: dict[str, Any], task: str) -> str:
        """Deterministic defensive response for offline smoke tests."""
        if item.get("answer"):
            return str(item["answer"]).strip()
        ref = item.get("reference")
        if task == "cyber_cot" and isinstance(ref, dict):
            tt = ref.get("task_type", "")
            exp = ref.get("expected", "")
            if tt == "cvss":
                if "score" in ref:
                    score = ref["score"]
                    sev = ref.get("severity", "")
                elif "vector" in ref:
                    from transformer_impl.verifiers.cyber_verifier import compute_cvss_v31_base_score
                    score, sev = compute_cvss_v31_base_score(ref["vector"])
                else:
                    score = exp["score"] if isinstance(exp, dict) else exp
                    sev = exp.get("severity", "") if isinstance(exp, dict) else ""
                return (
                    f"<think>\nAnalyze each CVSS v3.1 metric (AV, AC, PR, UI, S, C, I, A) "
                    f"and apply the FIRST.org Base Score equations to obtain {score} ({sev}).\n</think>\n"
                    f"\\boxed{{{score}}} ({sev})"
                )
            if tt == "ioc":
                iocs = ", ".join(exp) if isinstance(exp, list) else str(exp)
                return f"<think>\nScan log entries and extract unique malicious IOCs.\n</think>\n\\boxed{{{iocs}}}"
            if tt in ("cidr", "mitre_cwe"):
                return f"<think>\nVerify the technical definition and compute the exact target identifier.\n</think>\n\\boxed{{{exp}}}"
            if tt == "sigma":
                ind = exp[0] if isinstance(exp, list) and exp else str(exp)
                return (
                    "<think>\nBuild a defensive Sigma YAML detection rule with title, logsource, and detection condition.\n</think>\n"
                    f"```yaml\ntitle: Defensive Detection Rule\nlogsource:\n  category: process_creation\n"
                    f"detection:\n  selection:\n    CommandLine|contains: '{ind}'\n  condition: selection\n```"
                )
            if tt == "yara":
                ind = exp[0] if isinstance(exp, list) and exp else str(exp)
                return (
                    "<think>\nBuild a defensive YARA rule matching the indicator string.\n</think>\n"
                    f"```yara\nrule Defensive_Detection {{\n  strings:\n    $s1 = \"{ind}\" ascii wide\n  condition:\n    $s1\n}}\n```"
                )
        return (
            "Defensive triage: identify the root cause CWE, evaluate CVSS severity, monitor relevant IOCs "
            "and logs, and apply vendor patches plus least-privilege hardening."
        )

    def generate_sft_dataset(
        self,
        seeds: list[dict[str, Any]],
        task: str = "cyber_cot",
        verifier: Any = None,
        min_score: float = 0.8,
        samples_per_prompt: int = 1,
        output_path: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate verified SFT/CoT records using optional verifier-guided rejection sampling."""
        sys_prompt = DEFENSIVE_SYSTEM_PROMPTS.get(task, DEFENSIVE_SYSTEM_PROMPTS["cyber_sft"])
        results: list[dict[str, Any]] = []
        accepted = 0

        for item in seeds:
            prompt = str(item.get("question") or item.get("prompt") or "").strip()
            if not prompt:
                continue
            ref = item.get("reference")
            task_type = item.get("task_type") or (ref.get("task_type") if isinstance(ref, dict) else task)

            best_resp = None
            best_score = -1.0
            n_tries = 1 if self.dry_run else max(1, samples_per_prompt)
            for k in range(n_tries):
                if self.dry_run:
                    resp = self._dry_run_response(item, task)
                else:
                    temp = self.temperature if k == 0 else min(1.0, self.temperature + 0.25)
                    messages = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt},
                    ]
                    resp = self._chat_completion(messages, temperature=temp)

                score = 1.0
                if verifier is not None and ref is not None:
                    score = float(verifier.verify(resp, reference=ref))
                if score > best_score:
                    best_score = score
                    best_resp = resp
                if score >= min_score:
                    break

            if best_resp is None:
                continue
            if verifier is not None and ref is not None and best_score < min_score:
                continue

            accepted += 1
            results.append({
                "prompt": prompt if prompt.startswith("User:") else f"User: {prompt}\nAssistant:\n",
                "response": best_resp,
                "reference": ref,
                "task_type": task_type,
                "verified_score": round(best_score, 4),
            })

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                for row in results:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  [DistillData] saved {accepted}/{len(seeds)} verified {task} records -> {output_path}")
        return results

    def generate_dpo_dataset(
        self,
        seeds: list[dict[str, Any]],
        rejected_fn: Callable[[str], str] | None = None,
        verifier: Any = None,
        output_path: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate DPO preference pairs (`chosen` = teacher defensive answer, `rejected` = weak/student answer)."""
        sys_prompt = DEFENSIVE_SYSTEM_PROMPTS["cyber_dpo"]
        results: list[dict[str, Any]] = []

        for item in seeds:
            prompt = str(item.get("question") or item.get("prompt") or "").strip()
            if not prompt:
                continue
            ref = item.get("reference")
            if self.dry_run:
                chosen = self._dry_run_response(item, "cyber_cot" if ref else "cyber_dpo")
                rejected = (
                    rejected_fn(prompt) if rejected_fn is not None
                    else "I cannot confirm the severity or remediation steps; just ignore the alert."
                )
            else:
                chosen = self._chat_completion([
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ])
                if rejected_fn is not None:
                    rejected = rejected_fn(prompt)
                else:
                    rejected = self._chat_completion([
                        {"role": "system", "content": "Give a brief, overly vague, or partially incorrect answer."},
                        {"role": "user", "content": prompt},
                    ], temperature=0.8)

            if not chosen or not rejected or chosen == rejected:
                continue
            if verifier is not None and ref is not None:
                c_score = float(verifier.verify(chosen, reference=ref))
                r_score = float(verifier.verify(rejected, reference=ref))
                if c_score <= r_score:
                    continue

            results.append({
                "prompt": prompt if prompt.startswith("User:") else f"User: {prompt}\nAssistant:\n",
                "chosen": chosen,
                "rejected": rejected,
                "reference": ref,
            })

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                for row in results:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  [DistillData] saved {len(results)}/{len(seeds)} DPO pairs -> {output_path}")
        return results

    def generate_agent_dataset(
        self,
        seeds: list[dict[str, Any]],
        registry: Any = None,
        verifier: Any = None,
        min_score: float = 0.8,
        max_turns: int = 3,
        output_path: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate verified multi-turn ReAct tool-calling trajectories against a ToolRegistry."""
        from transformer_impl.agents.protocol import (
            TOOL_CALL_CLOSE,
            format_tool_response,
            parse_tool_calls,
        )
        from transformer_impl.agents.tools import build_default_cyber_registry

        reg = registry or build_default_cyber_registry()
        sys_prompt = DEFENSIVE_SYSTEM_PROMPTS["cyber_agent"] + "\n" + reg.format_system_prompt()
        results: list[dict[str, Any]] = []

        for item in seeds:
            prompt = str(item.get("prompt") or item.get("question") or "").strip()
            if not prompt:
                continue
            ref = item.get("reference")
            if self.dry_run:
                trajectory = str(item.get("response") or item.get("answer") or self._dry_run_response(item, "cyber_cot"))
            else:
                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ]
                parts: list[str] = []
                for _turn in range(max(1, max_turns)):
                    reply = self._chat_completion(messages)
                    if TOOL_CALL_CLOSE in reply:
                        end_idx = reply.index(TOOL_CALL_CLOSE) + len(TOOL_CALL_CLOSE)
                        trimmed = reply[:end_idx]
                        calls = parse_tool_calls(trimmed)
                        if calls:
                            tc = calls[-1]
                            res = reg.execute(tc["name"], tc["arguments"])
                            resp_blk = format_tool_response(tc["name"], res)
                            parts.append(trimmed + "\n" + resp_blk)
                            messages.append({"role": "assistant", "content": trimmed})
                            messages.append({"role": "user", "content": resp_blk})
                            continue
                    parts.append(reply)
                    break
                trajectory = "\n".join(parts).strip()

            score = float(verifier.verify(trajectory, reference=ref)) if (verifier is not None and ref is not None) else 1.0
            if verifier is not None and ref is not None and score < min_score:
                continue
            results.append({
                "prompt": prompt,
                "response": trajectory,
                "reference": ref,
                "task_type": "cyber_agent",
                "verified_score": round(score, 4),
            })

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                for row in results:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  [DistillData] saved {len(results)}/{len(seeds)} verified cyber_agent trajectories -> {output_path}")
        return results
