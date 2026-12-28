"""Deterministic read-only defensive cybersecurity tool sandbox (zero shell/network I/O)."""
import base64
from dataclasses import dataclass
import ipaddress
from typing import Any, Callable
import yaml

from transformer_impl.verifiers.cyber_verifier import compute_cvss_v31_base_score
from .cve_store import CVEIndex, DEFAULT_CVE_DB_PATH


TOOL_PACK_REGISTRY: dict[str, Callable[..., "ToolRegistry"]] = {}


def register_tool_pack(name: str):
    def decorator(fn: Callable[..., "ToolRegistry"]):
        TOOL_PACK_REGISTRY[name] = fn
        return fn
    return decorator


def get_tool_pack(name: str = "cyber", **kwargs) -> "ToolRegistry":
    if name not in TOOL_PACK_REGISTRY:
        raise ValueError(f"Unknown tool pack: {name}. Available: {sorted(TOOL_PACK_REGISTRY.keys())}")
    return TOOL_PACK_REGISTRY[name](**kwargs)


_CVE_DB: dict[str, dict[str, Any]] = {
    "CVE-2021-44228": {
        "name": "Log4Shell",
        "cvss": 10.0,
        "severity": "CRITICAL",
        "cwe": "CWE-502",
        "summary": "Unauthenticated RCE in Apache Log4j 2 via JNDI lookup injection.",
        "mitigation": "Upgrade Log4j to 2.17.1+, disable JNDI lookups, block outbound LDAP/RMI.",
    },
    "CVE-2024-3094": {
        "name": "XZ Utils Backdoor",
        "cvss": 10.0,
        "severity": "CRITICAL",
        "cwe": "CWE-506",
        "summary": "Supply-chain backdoor in XZ Utils 5.6.0/5.6.1 targeting OpenSSH authentication.",
        "mitigation": "Downgrade/upgrade to clean 5.4.x or 5.6.2+ packages and audit build pipelines.",
    },
    "CVE-2014-0160": {
        "name": "Heartbleed",
        "cvss": 7.5,
        "severity": "HIGH",
        "cwe": "CWE-125",
        "summary": "TLS heartbeat buffer over-read in OpenSSL leaking server memory.",
        "mitigation": "Upgrade OpenSSL, revoke/reissue TLS certificates, and rotate secrets.",
    },
    "CVE-2017-0144": {
        "name": "EternalBlue",
        "cvss": 8.1,
        "severity": "HIGH",
        "cwe": "CWE-119",
        "summary": "SMBv1 remote code execution vulnerability on unpatched Windows hosts.",
        "mitigation": "Apply MS17-010, disable SMBv1, and block TCP/445 at network boundaries.",
    },
    "CVE-2023-4966": {
        "name": "Citrix Bleed",
        "cvss": 9.4,
        "severity": "CRITICAL",
        "cwe": "CWE-119",
        "summary": "Sensitive session token disclosure in NetScaler ADC and NetScaler Gateway.",
        "mitigation": "Patch NetScaler, terminate all active/persistent sessions, and rotate credentials.",
    },
    "CVE-2021-26855": {
        "name": "ProxyLogon",
        "cvss": 9.8,
        "severity": "CRITICAL",
        "cwe": "CWE-918",
        "summary": "SSRF enabling authentication bypass on Microsoft Exchange Server.",
        "mitigation": "Install Exchange security updates, restrict OWA/ECP exposure, inspect web shells.",
    },
    "CVE-2023-34362": {
        "name": "MOVEit Transfer SQLi",
        "cvss": 9.8,
        "severity": "CRITICAL",
        "cwe": "CWE-89",
        "summary": "Unauthenticated SQL injection in Progress MOVEit Transfer leading to RCE.",
        "mitigation": "Patch MOVEit, block external HTTP/HTTPS temporarily, hunt for anomalous web shells.",
    },
    "CVE-2014-6271": {
        "name": "Shellshock",
        "cvss": 9.8,
        "severity": "CRITICAL",
        "cwe": "CWE-78",
        "summary": "GNU Bash command injection via crafted environment variables (CGI/SSH).",
        "mitigation": "Upgrade Bash to patched release and restrict exposed CGI endpoints.",
    },
    "CVE-2022-22965": {
        "name": "Spring4Shell",
        "cvss": 9.8,
        "severity": "CRITICAL",
        "cwe": "CWE-94",
        "summary": "Data binding RCE in Spring Framework on JDK 9+ deployed as WAR on Tomcat.",
        "mitigation": "Upgrade Spring Framework to 5.3.18+/5.2.20+ and Apache Tomcat.",
    },
    "CVE-2024-21762": {
        "name": "FortiOS OOB Write",
        "cvss": 9.8,
        "severity": "CRITICAL",
        "cwe": "CWE-787",
        "summary": "Out-of-bounds write in FortiOS SSL VPN allowing unauthenticated RCE.",
        "mitigation": "Upgrade FortiOS immediately or disable SSL VPN until patched.",
    },
}

_MITRE_DB: dict[str, dict[str, str]] = {
    "T1059.001": {"name": "Command and Scripting Interpreter: PowerShell", "tactic": "Execution"},
    "T1190": {"name": "Exploit Public-Facing Application", "tactic": "Initial Access"},
    "T1110": {"name": "Brute Force", "tactic": "Credential Access"},
    "T1053.005": {"name": "Scheduled Task/Job: Scheduled Task", "tactic": "Persistence"},
    "T1566.002": {"name": "Phishing: Spearphishing Link", "tactic": "Initial Access"},
    "T1078": {"name": "Valid Accounts", "tactic": "Defense Evasion / Initial Access"},
    "T1021": {"name": "Remote Services", "tactic": "Lateral Movement"},
    "T1486": {"name": "Data Encrypted for Impact", "tactic": "Impact"},
    "T1003": {"name": "OS Credential Dumping", "tactic": "Credential Access"},
    "T1071": {"name": "Application Layer Protocol", "tactic": "Command and Control"},
    "T1105": {"name": "Ingress Tool Transfer", "tactic": "Command and Control"},
    "T1055": {"name": "Process Injection", "tactic": "Defense Evasion / Privilege Escalation"},
}

_CWE_DB: dict[str, dict[str, str]] = {
    "CWE-79": {"name": "Cross-Site Scripting (XSS)", "mitigation": "Context-aware output encoding, strict CSP, HttpOnly cookies."},
    "CWE-89": {"name": "SQL Injection", "mitigation": "Use parameterized queries/prepared statements and least-privilege DB accounts."},
    "CWE-78": {"name": "OS Command Injection", "mitigation": "Avoid shell invocation; use parameterized APIs (shell=False) and allowlists."},
    "CWE-22": {"name": "Path Traversal", "mitigation": "Canonicalize paths and enforce base directory allowlist checks."},
    "CWE-352": {"name": "Cross-Site Request Forgery (CSRF)", "mitigation": "Anti-CSRF tokens, SameSite cookies, Origin/Referer validation."},
    "CWE-918": {"name": "Server-Side Request Forgery (SSRF)", "mitigation": "Strict outbound allowlists, block RFC1918/metadata IPs, enforce IMDSv2."},
    "CWE-287": {"name": "Improper Authentication", "mitigation": "Enforce MFA, strong session management, and rate limiting."},
    "CWE-862": {"name": "Missing Authorization", "mitigation": "Centralized server-side deny-by-default authorization checks."},
    "CWE-639": {"name": "Authorization Bypass Through User-Controlled Key (IDOR)", "mitigation": "Bind object lookups to authenticated user ownership."},
    "CWE-502": {"name": "Deserialization of Untrusted Data", "mitigation": "Avoid unsafe native deserialization; use schema-validated JSON."},
    "CWE-611": {"name": "Improper Restriction of XML External Entity (XXE)", "mitigation": "Disable DTDs and external entity resolution in XML parsers."},
    "CWE-200": {"name": "Exposure of Sensitive Information", "mitigation": "Minimize sensitive responses/logs and redact credentials."},
}

_DEFAULT_SIEM_LOGS: list[str] = [
    "2026-05-01T08:12:04Z ALERT src=198.51.100.42 dst=10.20.30.15 port=443 proto=TCP sig=CVE-2021-44228_JNDI action=BLOCKED",
    "2026-05-01T08:14:29Z ALERT src=203.0.113.77 dst=10.20.30.22 port=22 proto=TCP sig=SSH_BRUTE_FORCE count=142 technique=T1110",
    "2026-05-01T08:19:55Z ALERT host=WKSTN-04 proc=powershell.exe cmd=-EncodedCommand JABhAD0AMgA= technique=T1059.001 action=DETECTED",
    "2026-05-01T08:25:11Z ALERT src=192.0.2.88 dst=10.20.30.10 port=80 proto=TCP sig=SQLI_PROBE cwe=CWE-89 action=BLOCKED",
    "2026-05-01T08:31:40Z INFO src=10.20.30.5 dst=198.51.100.99 port=443 proto=TCP host=cdn-update.example.test bytes=4096 action=ALLOW",
    "2026-05-01T08:40:02Z ALERT src=198.51.100.130 dst=172.16.4.12 port=445 proto=TCP sig=SMBV1_SCAN cve=CVE-2017-0144 action=BLOCKED",
    "2026-05-01T08:44:18Z ALERT src=203.0.113.19 dst=10.20.30.8 port=443 proto=TCP sig=SSRF_METADATA cwe=CWE-918 action=BLOCKED",
    "2026-05-01T08:52:09Z ALERT host=SRV-WEB-02 proc=vssadmin.exe cmd='delete shadows /all /quiet' technique=T1486 action=DETECTED",
]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]
    read_only: bool = True


class ToolRegistry:
    """Safe, read-only tool catalog with OpenAI schema export and exception-guarded execution."""

    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    def format_system_prompt(self) -> str:
        items = []
        for spec in self._tools.values():
            props = ",".join((spec.parameters.get("properties") or {}).keys())
            items.append(f"{spec.name}({props})")
        return (
            "Tools: " + "; ".join(items)
            + '. Call: <tool_call>{"name":"<tool>","arguments":{...}}</tool_call>'
        )

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = self._tools.get(str(name).strip())
        if spec is None:
            return {"error": f"Unknown tool: {name}", "available_tools": self.list_names()}
        args = arguments if isinstance(arguments, dict) else {}
        try:
            res = spec.handler(**args)
            return res if isinstance(res, dict) else {"value": res}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}


@register_tool_pack("cyber")
def build_default_cyber_registry(
    siem_logs: list[str] | None = None,
    cve_db_path: str | None = None,
) -> ToolRegistry:
    """Create the default 8-tool deterministic defensive cybersecurity sandbox.
    Automatically queries the local SQLite CVE index (`data/cve_index.sqlite`) when present.
    """
    logs = list(siem_logs) if siem_logs is not None else list(_DEFAULT_SIEM_LOGS)
    cve_index = CVEIndex(cve_db_path or DEFAULT_CVE_DB_PATH)
    reg = ToolRegistry()

    def _compute_cvss(vector: str) -> dict[str, Any]:
        score, sev = compute_cvss_v31_base_score(vector)
        return {"vector": vector.strip().upper(), "score": score, "severity": sev}

    def _inspect_cidr(cidr: str) -> dict[str, Any]:
        net = ipaddress.ip_network(str(cidr).strip(), strict=False)
        usable = max(0, net.num_addresses - 2) if net.prefixlen < 31 else net.num_addresses
        return {
            "cidr": str(net),
            "network": str(net.network_address),
            "broadcast": str(net.broadcast_address),
            "netmask": str(net.netmask),
            "usable_hosts": usable,
            "is_private": bool(net.is_private),
        }

    def _lookup_cve(cve_id: str) -> dict[str, Any]:
        key = str(cve_id).strip().upper()
        if key in _CVE_DB:
            return {"found": True, "cve_id": key, **_CVE_DB[key]}
        if cve_index.exists():
            hit = cve_index.lookup(key)
            if hit is not None:
                return hit
        return {"found": False, "cve_id": key, "note": "Not present in local offline CVE cache."}

    def _lookup_mitre(technique_id: str) -> dict[str, Any]:
        key = str(technique_id).strip().upper()
        if key in _MITRE_DB:
            return {"found": True, "technique_id": key, **_MITRE_DB[key]}
        parent = key.split(".")[0]
        if parent in _MITRE_DB:
            return {"found": True, "technique_id": parent, **_MITRE_DB[parent], "note": "Matched parent technique."}
        return {"found": False, "technique_id": key}

    def _lookup_cwe(cwe_id: str) -> dict[str, Any]:
        key = str(cwe_id).strip().upper()
        if not key.startswith("CWE-") and key.isdigit():
            key = f"CWE-{key}"
        if key in _CWE_DB:
            return {"found": True, "cwe_id": key, **_CWE_DB[key]}
        return {"found": False, "cwe_id": key}

    def _validate_sigma(rule_yaml: str) -> dict[str, Any]:
        errors: list[str] = []
        try:
            doc = yaml.safe_load(str(rule_yaml))
        except Exception as exc:
            return {"valid": False, "errors": [f"YAML parse error: {exc}"]}
        if not isinstance(doc, dict):
            return {"valid": False, "errors": ["Root document must be a YAML mapping."]}
        for req in ("title", "logsource", "detection"):
            if not doc.get(req):
                errors.append(f"Missing required field: '{req}'.")
        det = doc.get("detection")
        if not isinstance(det, dict) or not det.get("condition"):
            errors.append("Missing required 'detection.condition'.")
        return {"valid": len(errors) == 0, "errors": errors}

    def _decode_base64(payload: str) -> dict[str, Any]:
        raw = str(payload).strip()
        if len(raw) > 1024:
            return {"error": "Payload exceeds 1024-character sandbox limit."}
        pad = raw + "=" * ((4 - len(raw) % 4) % 4)
        decoded_bytes = base64.b64decode(pad, validate=False)
        # Heuristic: PowerShell -EncodedCommand uses UTF-16LE (many null bytes)
        if b"\x00" in decoded_bytes[:16]:
            text = decoded_bytes.decode("utf-16le", errors="replace")
            enc = "utf-16le"
        else:
            text = decoded_bytes.decode("utf-8", errors="replace")
            enc = "utf-8"
        return {"encoding": enc, "decoded": text[:512]}

    def _query_siem_logs(query: str) -> dict[str, Any]:
        q = str(query).strip().lower()
        matches = [line for line in logs if q in line.lower()] if q else logs[:5]
        return {"query": query, "count": len(matches), "matches": matches[:5]}

    reg.register(ToolSpec(
        name="compute_cvss",
        description="Compute official FIRST.org CVSS v3.1 Base Score and severity band.",
        parameters={"type": "object", "properties": {"vector": {"type": "string"}}, "required": ["vector"]},
        handler=_compute_cvss,
    ))
    reg.register(ToolSpec(
        name="inspect_cidr",
        description="Inspect an IPv4 CIDR block (network, broadcast, netmask, usable hosts).",
        parameters={"type": "object", "properties": {"cidr": {"type": "string"}}, "required": ["cidr"]},
        handler=_inspect_cidr,
    ))
    reg.register(ToolSpec(
        name="lookup_cve",
        description="Look up known CVE metadata (CVSS, severity, CWE, summary, mitigation).",
        parameters={"type": "object", "properties": {"cve_id": {"type": "string"}}, "required": ["cve_id"]},
        handler=_lookup_cve,
    ))
    reg.register(ToolSpec(
        name="lookup_mitre",
        description="Look up a MITRE ATT&CK technique ID (name and tactic).",
        parameters={"type": "object", "properties": {"technique_id": {"type": "string"}}, "required": ["technique_id"]},
        handler=_lookup_mitre,
    ))
    reg.register(ToolSpec(
        name="lookup_cwe",
        description="Look up a CWE identifier (name and defensive mitigation).",
        parameters={"type": "object", "properties": {"cwe_id": {"type": "string"}}, "required": ["cwe_id"]},
        handler=_lookup_cwe,
    ))
    reg.register(ToolSpec(
        name="validate_sigma",
        description="Validate a Sigma detection rule in YAML format.",
        parameters={"type": "object", "properties": {"rule_yaml": {"type": "string"}}, "required": ["rule_yaml"]},
        handler=_validate_sigma,
    ))
    reg.register(ToolSpec(
        name="decode_base64",
        description="Safely decode a Base64/UTF-16LE string (read-only, no execution).",
        parameters={"type": "object", "properties": {"payload": {"type": "string"}}, "required": ["payload"]},
        handler=_decode_base64,
    ))
    reg.register(ToolSpec(
        name="query_siem_logs",
        description="Search the sandbox SIEM alert logs by keyword, IP, CVE, CWE, or technique.",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        handler=_query_siem_logs,
    ))
    return reg
