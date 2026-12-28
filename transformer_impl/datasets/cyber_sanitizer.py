"""Sanitization pipeline for public HackerOne disclosed reports and raw vulnerability writeups.

Removes secrets/credentials/tokens, redacts PII (emails, public non-doc IPs), replaces live target
domains with RFC 2606 placeholders, strips inline attachments/base64 blobs, and neutralizes
weaponized exploit payloads while preserving defensive analysis (CWE, CVSS, root cause, remediation).
"""
from dataclasses import dataclass, field
import ipaddress
import re
from typing import Any


SAFE_REFERENCE_DOMAINS = {
    "nvd.nist.gov",
    "cve.mitre.org",
    "cwe.mitre.org",
    "attack.mitre.org",
    "owasp.org",
    "www.owasp.org",
    "first.org",
    "www.first.org",
    "cisa.gov",
    "www.cisa.gov",
    "example.com",
    "www.example.com",
    "target.example.com",
    "example.org",
    "example.net",
    "localhost",
}

_RFC_DOC_NETS = [
    ipaddress.ip_network("192.0.2.0/24"),      # TEST-NET-1
    ipaddress.ip_network("198.51.100.0/24"),   # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),    # TEST-NET-3
    ipaddress.ip_network("10.0.0.0/8"),        # RFC 1918
    ipaddress.ip_network("172.16.0.0/12"),     # RFC 1918
    ipaddress.ip_network("192.168.0.0/16"),    # RFC 1918
    ipaddress.ip_network("127.0.0.0/8"),       # Loopback
]

_RE_PEM_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL | re.IGNORECASE,
)
_RE_AWS_KEY = re.compile(r"\b(AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}\b")
_RE_GH_TOKEN = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b")
_RE_SLACK_TOKEN = re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")
_RE_STRIPE_KEY = re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b")
_RE_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_RE_AUTH_HEADER = re.compile(r"(?i)\b(Authorization\s*:\s*)(?:Bearer|Basic|Token)\s+[^\s\r\n,;]+")
_RE_COOKIE_HEADER = re.compile(r"(?im)^((?:Set-)?Cookie\s*:\s*)[^\r\n]+")
_RE_KV_SECRET = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|client_secret|api_key|apikey|access_token|auth_token|sessionid|csrf_token)"
    r"(\s*[:=]\s*['\"]?)([A-Za-z0-9_\-./+=]{6,})(['\"]?)"
)
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_RE_BASE64_DATA_URI = re.compile(r"data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=\s]{40,}")
_RE_H1_ATTACHMENT = re.compile(r"\{F\d+\}")
_RE_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_RE_HTML_TAG = re.compile(r"</?(?:div|span|p|br|img|a|table|tr|td|th|strong|em|b|i|ul|ol|li|pre|code|h[1-6])[^>]*>", re.I)
_RE_HOST_HEADER = re.compile(r"(?im)^(Host\s*:\s*)([^\s\r\n]+)")
_RE_URL = re.compile(r"https?://([A-Za-z0-9.-]+)(:\d+)?(/[^\s\"'<>)]*)?", re.I)

# Weaponized exploit payload patterns to neutralize
_RE_EXPLOIT_PATTERNS = [
    re.compile(r"bash\s+-i\s+>&\s*/dev/tcp/[^\s]+", re.I),
    re.compile(r"\b(?:nc|ncat|netcat)\s+(?:-[a-z]*e\s+\S+|\S+\s+\d+\s+-e\s+\S+)", re.I),
    re.compile(r"\bmsfvenom\b[^\n]*", re.I),
    re.compile(r"python3?\s+-c\s+['\"]import\s+socket[^'\"]+['\"]", re.I),
    re.compile(r"powershell(?:\.exe)?\s+-(?:enc|encodedcommand)\s+[A-Za-z0-9+/=]{16,}", re.I),
    re.compile(r"<script[^>]*>.*?</script>", re.I | re.S),
    re.compile(r"javascript\s*:\s*alert\s*\([^)]*\)", re.I),
    re.compile(r"(?i)(?:'|\"|%27)\s*(?:or|and)\s+1\s*=\s*1\s*(?:--|\#|/\*)?"),
]

_RE_BOILERPLATE_LINES = re.compile(
    r"(?im)^.*(?:"
    r"thanks for (?:the|your) report|"
    r"bounty (?:was )?awarded|"
    r"status changed to (?:triaged|resolved|closed|new|informative|duplicate)|"
    r"disclosed (?:on|at) \d{4}|"
    r"please keep this confidential|"
    r"reputation points?"
    r").*$"
)


@dataclass
class SanitizationReport:
    total_records: int = 0
    kept_records: int = 0
    filtered_out: int = 0
    secrets_redacted: int = 0
    pii_redacted: int = 0
    urls_sanitized: int = 0
    payloads_stripped: int = 0
    extras: dict[str, int] = field(default_factory=dict)

    def add_stats(self, stats: dict[str, int]):
        self.secrets_redacted += stats.get("secrets_redacted", 0)
        self.pii_redacted += stats.get("pii_redacted", 0)
        self.urls_sanitized += stats.get("urls_sanitized", 0)
        self.payloads_stripped += stats.get("payloads_stripped", 0)

    def summary(self) -> str:
        return (
            f"kept={self.kept_records}/{self.total_records} filtered={self.filtered_out} | "
            f"secrets={self.secrets_redacted} pii={self.pii_redacted} "
            f"urls={self.urls_sanitized} payloads={self.payloads_stripped}"
        )


def _is_safe_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True  # Not a valid IPv4 address (e.g., version number)
    return any(ip in net for net in _RFC_DOC_NETS)


def sanitize_security_text(text: str) -> tuple[str, dict[str, int]]:
    """Sanitize raw vulnerability text / HackerOne report body for defensive LLM training."""
    stats = {
        "secrets_redacted": 0,
        "pii_redacted": 0,
        "urls_sanitized": 0,
        "payloads_stripped": 0,
    }
    if not text:
        return "", stats

    out = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Strip binary/base64 attachments and markdown screenshot refs
    out, n = _RE_BASE64_DATA_URI.subn("[STRIPPED_BASE64_DATA]", out)
    stats["payloads_stripped"] += n
    out, n = _RE_H1_ATTACHMENT.subn("", out)
    stats["payloads_stripped"] += n
    out, n = _RE_MD_IMAGE.subn("[IMAGE_OMITTED]", out)
    stats["payloads_stripped"] += n

    # 2. Neutralize exploit payloads BEFORE URL/host cleanup
    for pat in _RE_EXPLOIT_PATTERNS:
        out, n = pat.subn("[SANITIZED_POC_EXAMPLE]", out)
        stats["payloads_stripped"] += n

    # 3. Redact private keys, cloud keys, tokens, JWTs, auth/cookie headers, KV secrets
    out, n = _RE_PEM_KEY.subn("[REDACTED_PRIVATE_KEY]", out)
    stats["secrets_redacted"] += n
    for pat, repl in [
        (_RE_AWS_KEY, "[REDACTED_AWS_KEY]"),
        (_RE_GH_TOKEN, "[REDACTED_TOKEN]"),
        (_RE_SLACK_TOKEN, "[REDACTED_TOKEN]"),
        (_RE_STRIPE_KEY, "[REDACTED_TOKEN]"),
        (_RE_JWT, "[REDACTED_JWT]"),
    ]:
        out, n = pat.subn(repl, out)
        stats["secrets_redacted"] += n
    out, n = _RE_AUTH_HEADER.subn(r"\1[REDACTED_TOKEN]", out)
    stats["secrets_redacted"] += n
    out, n = _RE_COOKIE_HEADER.subn(r"\1[REDACTED_COOKIE]", out)
    stats["secrets_redacted"] += n
    out, n = _RE_KV_SECRET.subn(r"\1\2[REDACTED_SECRET]\4", out)
    stats["secrets_redacted"] += n

    # 4. Redact emails and public non-RFC1918/non-doc IPv4 addresses
    out, n = _RE_EMAIL.subn("[REDACTED_EMAIL]", out)
    stats["pii_redacted"] += n

    def _replace_ip(m: re.Match) -> str:
        ip_s = m.group(0)
        try:
            octets = [int(x) for x in ip_s.split(".")]
            if any(o > 255 for o in octets):
                return ip_s
        except ValueError:
            return ip_s
        if _is_safe_ip(ip_s):
            return ip_s
        stats["pii_redacted"] += 1
        return "[REDACTED_IP]"

    out = _RE_IPV4.sub(_replace_ip, out)

    # 5. Sanitize live URLs and Host headers (preserve authoritative security reference domains)
    def _replace_host(m: re.Match) -> str:
        host = m.group(2).split(":")[0].lower()
        if host in SAFE_REFERENCE_DOMAINS or host.endswith(".example.com"):
            return m.group(0)
        stats["urls_sanitized"] += 1
        return f"{m.group(1)}target.example.com"

    out = _RE_HOST_HEADER.sub(_replace_host, out)

    def _replace_url(m: re.Match) -> str:
        host = m.group(1).lower()
        port = m.group(2) or ""
        path = m.group(3) or ""
        if host in SAFE_REFERENCE_DOMAINS or host.endswith(".example.com"):
            return m.group(0)
        stats["urls_sanitized"] += 1
        return f"https://target.example.com{port}{path[:80]}"

    out = _RE_URL.sub(_replace_url, out)

    # 6. Strip HTML boilerplate & HackerOne chatter
    out = _RE_HTML_TAG.sub(" ", out)
    out = _RE_BOILERPLATE_LINES.sub("", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip(), stats


_CWE_REMEDIATION_HINTS = {
    "CWE-79": "Apply context-aware output encoding, enforce a strict Content-Security-Policy (CSP), and sanitize untrusted HTML.",
    "CWE-89": "Use parameterized queries/prepared statements, strict allowlist validation, and least-privilege DB accounts.",
    "CWE-78": "Avoid invoking OS shells; use parameterized subprocess APIs and strict input allowlisting.",
    "CWE-22": "Canonicalize paths, enforce allowlisted base directory checks, and reject traversal sequences.",
    "CWE-352": "Enforce anti-CSRF tokens, SameSite cookie attributes, and verify Origin/Referer headers.",
    "CWE-918": "Restrict outbound requests with a strict domain/IP allowlist, block link-local/metadata IPs, enforce IMDSv2, and disable redirects.",
    "CWE-287": "Enforce strong authentication, MFA, rate limiting, and secure server-side session management.",
    "CWE-862": "Enforce centralized server-side authorization checks on every object and action (deny by default).",
    "CWE-639": "Bind resource access checks to the authenticated user identity instead of trusting client-supplied IDs.",
    "CWE-502": "Avoid unsafe native deserialization; use strict schema-validated JSON and integrity verification.",
    "CWE-611": "Disable external entities and DTD processing in XML parsers.",
    "CWE-200": "Minimize sensitive data exposure in responses/logs, redact secrets, and enforce proper access controls.",
}


def _extract_cwe(weakness_raw: Any, text: str) -> str:
    if isinstance(weakness_raw, dict):
        name = str(weakness_raw.get("name") or weakness_raw.get("id") or "")
    else:
        name = str(weakness_raw or "")
    m = re.search(r"CWE-\d+", name, re.I)
    if m:
        return m.group(0).upper()
    m = re.search(r"CWE-\d+", text, re.I)
    if m:
        return m.group(0).upper()
    low = (name + " " + text[:250]).lower()
    mapping = [
        ("cross-site scripting", "CWE-79"), ("xss", "CWE-79"),
        ("sql injection", "CWE-89"), ("sqli", "CWE-89"),
        ("command injection", "CWE-78"), ("path traversal", "CWE-22"),
        ("csrf", "CWE-352"), ("cross-site request forgery", "CWE-352"),
        ("ssrf", "CWE-918"), ("server-side request forgery", "CWE-918"),
        ("idor", "CWE-639"), ("insecure direct object", "CWE-639"),
        ("xxe", "CWE-611"), ("deserialization", "CWE-502"),
        ("information disclosure", "CWE-200"), ("improper authentication", "CWE-287"),
        ("missing authorization", "CWE-862"), ("broken access", "CWE-862"),
    ]
    for needle, cwe in mapping:
        if needle in low:
            return cwe
    return ""


def _extract_severity_cvss(row: dict[str, Any]) -> tuple[str, str]:
    sev = ""
    cvss = ""
    raw_sev = row.get("severity") or row.get("severity_rating") or ""
    if isinstance(raw_sev, dict):
        sev = str(raw_sev.get("rating") or raw_sev.get("severity") or "").strip().upper()
        score = raw_sev.get("score")
        if score is not None and str(score).strip():
            cvss = str(score).strip()
    elif isinstance(raw_sev, str):
        sev = raw_sev.strip().upper()
    if not cvss:
        for k in ("cvss", "cvss_score", "base_score", "cvss_v3_score"):
            if row.get(k) is not None and str(row.get(k)).strip():
                cvss = str(row.get(k)).strip()
                break
    return sev, cvss


def sanitize_hackerone_record(row: dict[str, Any], max_body_chars: int = 1200) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Normalize and sanitize a HackerOne disclosed vulnerability report record."""
    title_raw = str(row.get("title") or row.get("name") or "").strip()
    body_raw = str(
        row.get("vulnerability_information")
        or row.get("description")
        or row.get("report")
        or row.get("summary")
        or row.get("text")
        or ""
    ).strip()

    # Check nested `summaries` list if body is short
    if len(body_raw) < 60 and isinstance(row.get("summaries"), list):
        parts = [str(s.get("content") or "") for s in row["summaries"] if isinstance(s, dict)]
        body_raw = "\n".join(p for p in parts if p.strip()).strip()

    title, s1 = sanitize_security_text(title_raw)
    body, s2 = sanitize_security_text(body_raw)
    stats = {k: s1[k] + s2[k] for k in s1}

    if len(body) < 80:
        return None, stats

    if len(body) > max_body_chars:
        body = body[:max_body_chars].rsplit(" ", 1)[0] + "..."

    cwe = _extract_cwe(row.get("weakness") or row.get("cwe") or row.get("cwe_id"), f"{title}\n{body}")
    severity, cvss = _extract_severity_cvss(row)

    cve_raw = row.get("cve_ids") or row.get("cve") or []
    if isinstance(cve_raw, str):
        cve_ids = re.findall(r"CVE-\d{4}-\d{4,7}", cve_raw, re.I)
    elif isinstance(cve_raw, list):
        cve_ids = [str(x).upper() for x in cve_raw if re.match(r"CVE-\d{4}-\d{4,7}", str(x), re.I)]
    else:
        cve_ids = []

    remediation = _CWE_REMEDIATION_HINTS.get(
        cwe,
        "Apply vendor security patches, validate all untrusted inputs strictly, enforce least privilege, and add detection telemetry.",
    )

    header_bits = []
    if title:
        header_bits.append(f"Title: {title}")
    if cve_ids:
        header_bits.append(f"CVE: {', '.join(cve_ids[:3])}")
    if cwe:
        header_bits.append(f"CWE: {cwe}")
    if severity:
        header_bits.append(f"Severity: {severity}")
    if cvss:
        header_bits.append(f"CVSS: {cvss}")
    header = " | ".join(header_bits)

    clean_text = (
        f"[Sanitized Vulnerability Report]\n{header}\n\n"
        f"Technical Analysis:\n{body}\n\n"
        f"Defensive Remediation:\n{remediation}"
    )

    return {
        "title": title,
        "cwe": cwe,
        "severity": severity,
        "cvss": cvss,
        "cve_ids": cve_ids,
        "summary": body,
        "remediation_hint": remediation,
        "text": clean_text,
    }, stats
