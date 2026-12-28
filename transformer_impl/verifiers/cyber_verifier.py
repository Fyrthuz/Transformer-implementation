"""Deterministic Cybersecurity Verifiers for GRPO-R1, Rejection Sampling & Benchmarks.

Pure Python stdlib (`math`, `re`, `ipaddress`, `yaml`), optional `yara` compilation if installed.
"""
import ipaddress
import math
import re
from typing import Any
import yaml

from .base import BaseVerifier, register_verifier


# Official FIRST.org CVSS v3.1 Metric Weights
_CVSS31_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
_CVSS31_AC = {"L": 0.77, "H": 0.44}
_CVSS31_PR_U = {"N": 0.85, "L": 0.62, "H": 0.27}
_CVSS31_PR_C = {"N": 0.85, "L": 0.68, "H": 0.50}
_CVSS31_UI = {"N": 0.85, "R": 0.62}
_CVSS31_CIA = {"N": 0.00, "L": 0.22, "H": 0.56}


def _cvss31_roundup(val: float) -> float:
    """Official FIRST.org CVSS v3.1 Roundup function (avoids IEEE-754 rounding drift)."""
    int_input = round(val * 100000)
    if (int_input % 10000) == 0:
        return int_input / 100000.0
    return (math.floor(int_input / 10000) + 1) / 10.0


def cvss31_severity_band(score: float) -> str:
    if score <= 0.0:
        return "NONE"
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"


def compute_cvss_v31_base_score(vector: str) -> tuple[float, str]:
    """Compute official FIRST.org CVSS v3.1 Base Score and severity band from vector string."""
    v = vector.strip().upper()
    if v.startswith("CVSS:3.1/") or v.startswith("CVSS:3.0/"):
        v = v.split("/", 1)[1]
    parts = {}
    for seg in v.split("/"):
        if ":" in seg:
            k, val = seg.split(":", 1)
            parts[k.strip()] = val.strip()

    required = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")
    missing = [k for k in required if k not in parts]
    if missing:
        raise ValueError(f"Invalid CVSS v3.1 vector '{vector}': missing {missing}")

    scope = parts["S"]
    if scope not in ("U", "C"):
        raise ValueError(f"Invalid Scope value '{scope}' in CVSS vector")

    av = _CVSS31_AV[parts["AV"]]
    ac = _CVSS31_AC[parts["AC"]]
    pr = (_CVSS31_PR_C if scope == "C" else _CVSS31_PR_U)[parts["PR"]]
    ui = _CVSS31_UI[parts["UI"]]
    c = _CVSS31_CIA[parts["C"]]
    i = _CVSS31_CIA[parts["I"]]
    a = _CVSS31_CIA[parts["A"]]

    iss = 1.0 - ((1.0 - c) * (1.0 - i) * (1.0 - a))
    if scope == "U":
        impact = 6.42 * iss
    else:
        impact = 7.52 * (iss - 0.029) - 3.25 * ((iss - 0.02) ** 15)

    exploitability = 8.22 * av * ac * pr * ui

    if impact <= 0:
        base_score = 0.0
    elif scope == "U":
        base_score = _cvss31_roundup(min(impact + exploitability, 10.0))
    else:
        base_score = _cvss31_roundup(min(1.08 * (impact + exploitability), 10.0))

    return base_score, cvss31_severity_band(base_score)


def _after_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _extract_boxed(text: str) -> str | None:
    target = _after_think(text)
    matches = re.findall(r"\\boxed\{([^{}]+)\}", target)
    if matches:
        return matches[-1].strip()
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        return matches[-1].strip()
    return None


@register_verifier("cyber_cvss")
class CVSSVerifier(BaseVerifier):
    """Verifies CVSS v3.1 Base Score (and optional severity band) against reference vector or dict."""

    def __init__(self, config: dict | None = None, tolerance: float = 0.05):
        super().__init__(config=config)
        cfg = config or {}
        self.tolerance = float(cfg.get("tolerance", tolerance))

    def verify(self, completion: str, reference: Any = None, **kwargs) -> float:
        if reference is None or not completion:
            return 0.0
        exp_sev = None
        if isinstance(reference, dict):
            if "vector" in reference:
                exp_score, exp_sev = compute_cvss_v31_base_score(reference["vector"])
            else:
                exp_score = float(reference.get("score", reference.get("expected", 0.0)))
                exp_sev = str(reference.get("severity") or cvss31_severity_band(exp_score)).upper()
        elif isinstance(reference, str) and "AV:" in reference.upper():
            exp_score, exp_sev = compute_cvss_v31_base_score(reference)
        else:
            exp_score = float(reference)
            exp_sev = cvss31_severity_band(exp_score)

        target = _extract_boxed(completion) or _after_think(completion)
        nums = re.findall(r"\b(10(?:\.0+)?|[0-9](?:\.[0-9]+)?)\b", target)
        if not nums:
            return 0.0
        pred_score = float(nums[-1] if _extract_boxed(completion) is None else nums[0])

        if abs(pred_score - exp_score) <= self.tolerance:
            return 1.0
        if abs(pred_score - exp_score) <= 0.3:
            return 0.5
        if exp_sev and exp_sev in _after_think(completion).upper():
            return 0.25
        return 0.0


@register_verifier("cyber_cidr")
class CIDRVerifier(BaseVerifier):
    """Verifies IPv4 CIDR / subnetting answers (network, broadcast, usable hosts, containment)."""

    def verify(self, completion: str, reference: Any = None, **kwargs) -> float:
        if reference is None or not completion:
            return 0.0
        if isinstance(reference, dict):
            expected = str(reference.get("expected", "")).strip()
            if not expected and "cidr" in reference and "query" in reference:
                net = ipaddress.ip_network(reference["cidr"], strict=False)
                q = reference["query"]
                if q == "network":
                    expected = str(net.network_address)
                elif q == "broadcast":
                    expected = str(net.broadcast_address)
                elif q == "usable_hosts":
                    expected = str(max(0, net.num_addresses - 2) if net.prefixlen < 31 else net.num_addresses)
                elif q == "netmask":
                    expected = str(net.netmask)
        else:
            expected = str(reference).strip()

        if not expected:
            return 0.0

        boxed = _extract_boxed(completion)
        candidate = (boxed or _after_think(completion)).strip()
        exp_norm = expected.lower().replace(",", "")
        cand_norm = candidate.lower().replace(",", "")

        if exp_norm == cand_norm:
            return 1.0
        # Word-boundary containment check for IPs/integers/booleans
        if re.search(rf"(?<![\w.]){re.escape(exp_norm)}(?![\w.])", cand_norm):
            return 1.0
        return 0.0


_RE_IOC_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_RE_IOC_CVE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)
_RE_IOC_HASH = re.compile(r"\b[0-9a-fA-F]{64}\b|\b[0-9a-fA-F]{40}\b|\b[0-9a-fA-F]{32}\b")
_RE_IOC_DOMAIN = re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|net|org|io|info|biz|ru|cn|xyz|top|tk|local|test)\b", re.I)


def _extract_iocs(text: str) -> set[str]:
    found = set()
    for m in _RE_IOC_IP.findall(text):
        try:
            ipaddress.ip_address(m)
            found.add(m.lower())
        except ValueError:
            pass
    for m in _RE_IOC_CVE.findall(text):
        found.add(m.upper())
    for m in _RE_IOC_HASH.findall(text):
        found.add(m.lower())
    for m in _RE_IOC_DOMAIN.findall(text):
        found.add(m.lower())
    return found


@register_verifier("cyber_ioc")
class IOCVerifier(BaseVerifier):
    """Extracts IOCs (IPv4, domains, hashes, CVE IDs) and returns F1 score against reference set."""

    def verify(self, completion: str, reference: Any = None, **kwargs) -> float:
        if reference is None or not completion:
            return 0.0
        raw_exp = reference.get("expected", []) if isinstance(reference, dict) else reference
        if isinstance(raw_exp, str):
            exp_items = {x.strip() for x in re.split(r"[,;\s]+", raw_exp) if x.strip()}
        else:
            exp_items = {str(x).strip() for x in raw_exp if str(x).strip()}
        exp_norm = {x.upper() if x.upper().startswith("CVE-") else x.lower() for x in exp_items}
        if not exp_norm:
            return 0.0

        boxed = _extract_boxed(completion)
        target = boxed if boxed is not None else _after_think(completion)
        pred = _extract_iocs(target)
        if not pred:
            # Fallback direct substring match
            pred = {x for x in exp_norm if x.lower() in target.lower()}
        if not pred:
            return 0.0

        tp = len(pred & exp_norm)
        if tp == 0:
            return 0.0
        precision = tp / len(pred)
        recall = tp / len(exp_norm)
        return 2.0 * precision * recall / (precision + recall)


@register_verifier("cyber_mitre_cwe")
class MitreCWEVerifier(BaseVerifier):
    """Verifies MITRE ATT&CK technique IDs (Txxxx[.xxx]) and CWE IDs (CWE-xx)."""

    def verify(self, completion: str, reference: Any = None, **kwargs) -> float:
        if reference is None or not completion:
            return 0.0
        raw = reference.get("expected", "") if isinstance(reference, dict) else reference
        exp = str(raw).strip().upper()
        if not exp:
            return 0.0

        boxed = _extract_boxed(completion)
        target = (boxed or _after_think(completion)).upper()

        if exp.startswith("CWE-"):
            preds = re.findall(r"CWE-\d+", target)
            return 1.0 if exp in preds else 0.0

        preds = re.findall(r"T\d{4}(?:\.\d{3})?", target)
        if exp in preds:
            return 1.0
        # Partial credit for matching parent technique (e.g. T1059 for T1059.001)
        parent = exp.split(".")[0]
        if parent in {p.split(".")[0] for p in preds}:
            return 0.5
        return 0.0


def _extract_code_block(text: str, lang_hint: str = "") -> str:
    target = _after_think(text)
    if lang_hint:
        m = re.search(rf"```{lang_hint}\s*(.*?)```", target, re.I | re.S)
        if m:
            return m.group(1).strip()
    m = re.search(r"```[a-zA-Z0-9_-]*\s*(.*?)```", target, re.S)
    if m:
        return m.group(1).strip()
    return target.strip()


@register_verifier("cyber_rule")
class DetectionRuleVerifier(BaseVerifier):
    """Validates Sigma YAML detection rules and YARA rule syntax (+ optional real yara compile)."""

    def verify(self, completion: str, reference: Any = None, **kwargs) -> float:
        if not completion:
            return 0.0
        rule_type = "sigma"
        keywords: list[str] = []
        if isinstance(reference, dict):
            rule_type = str(reference.get("task_type") or reference.get("rule_type") or "sigma").lower()
            exp = reference.get("expected")
            if isinstance(exp, list):
                keywords = [str(k) for k in exp if str(k).strip()]
            elif isinstance(exp, str) and exp.strip():
                keywords = [exp.strip()]
        elif isinstance(reference, str):
            low = reference.lower()
            if "yara" in low:
                rule_type = "yara"
            elif reference.strip():
                keywords = [reference.strip()]

        if rule_type == "yara":
            return self._verify_yara(completion, keywords)
        return self._verify_sigma(completion, keywords)

    def _verify_sigma(self, completion: str, keywords: list[str]) -> float:
        raw = _extract_code_block(completion, "ya?ml")
        try:
            doc = yaml.safe_load(raw)
        except Exception:
            return 0.0
        if not isinstance(doc, dict):
            return 0.0

        score = 0.0
        required = ("title", "logsource", "detection")
        present = sum(1 for k in required if doc.get(k))
        score += 0.5 * (present / len(required))

        det = doc.get("detection")
        has_condition = isinstance(det, dict) and bool(det.get("condition"))
        if has_condition:
            score += 0.25

        if keywords:
            raw_low = raw.lower()
            hits = sum(1 for kw in keywords if kw.lower() in raw_low)
            score += 0.25 * (hits / len(keywords))
        elif present == len(required) and has_condition:
            score += 0.25
        return round(min(1.0, score), 4)

    def _verify_yara(self, completion: str, keywords: list[str]) -> float:
        raw = _extract_code_block(completion, "yara?")
        if not re.search(r"\brule\s+[A-Za-z_][A-Za-z0-9_]*\s*\{", raw):
            return 0.0
        if raw.count("{") != raw.count("}") or raw.count("{") == 0:
            return 0.0

        score = 0.4
        if re.search(r"\bcondition\s*:", raw):
            score += 0.3
        if re.search(r"\bstrings\s*:", raw):
            score += 0.1

        # Bonus / strict check using real yara library if installed
        try:
            import yara
            yara.compile(source=raw)
        except ImportError:
            pass
        except Exception:
            return min(score, 0.2)

        if keywords:
            raw_low = raw.lower()
            hits = sum(1 for kw in keywords if kw.lower() in raw_low)
            score += 0.2 * (hits / len(keywords))
        else:
            score += 0.2
        return round(min(1.0, score), 4)


@register_verifier("cyber")
class CyberTaskVerifier(BaseVerifier):
    """Unified dispatcher for deterministic cybersecurity tasks."""

    def __init__(self, config: dict | None = None, tolerance: float = 0.05):
        super().__init__(config=config)
        cfg = config or {}
        tol = float(cfg.get("tolerance", tolerance))
        self._cvss = CVSSVerifier(tolerance=tol)
        self._cidr = CIDRVerifier(config=config)
        self._ioc = IOCVerifier(config=config)
        self._mitre_cwe = MitreCWEVerifier(config=config)
        self._rule = DetectionRuleVerifier(config=config)

    def verify(self, completion: str, reference: Any = None, **kwargs) -> float:
        if reference is None or not completion:
            return 0.0
        if isinstance(reference, dict):
            task_type = str(reference.get("task_type") or "").lower()
            if task_type == "cvss":
                return self._cvss.verify(completion, reference)
            if task_type == "cidr":
                return self._cidr.verify(completion, reference)
            if task_type == "ioc":
                return self._ioc.verify(completion, reference)
            if task_type in ("mitre_cwe", "mitre", "cwe"):
                return self._mitre_cwe.verify(completion, reference)
            if task_type in ("sigma", "yara", "rule"):
                return self._rule.verify(completion, reference)
            # Fall back to expected value auto-detection
            exp = reference.get("expected")
            return self.verify(completion, exp)

        ref_s = str(reference).strip()
        if ref_s.upper().startswith("CVSS:") or "AV:" in ref_s.upper():
            return self._cvss.verify(completion, ref_s)
        if re.match(r"^(CWE-\d+|T\d{4}(\.\d{3})?)$", ref_s.upper()):
            return self._mitre_cwe.verify(completion, ref_s)
        if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", ref_s):
            return self._cidr.verify(completion, ref_s)
        if re.match(r"^\d+(?:\.\d+)?$", ref_s):
            return self._cvss.verify(completion, ref_s)
        return self._ioc.verify(completion, ref_s)
