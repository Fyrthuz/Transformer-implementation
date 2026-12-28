"""Polite client for HackerOne's public Hacktivity GraphQL + disclosed report JSON endpoints.

Every fetched report is passed through `sanitize_hackerone_record()` before writing JSONL
ready for both `pretrain_cybersec` (`text`) and `sft_cybersec` (`prompt`, `response`).
Stops cleanly on non-JSON / HTTP 403 / anti-bot responses without bypassing any gate.
"""
import json
import os
import time
from typing import Any
import httpx

from .cyber_sanitizer import SanitizationReport, sanitize_hackerone_record


HACKERONE_GRAPHQL_URL = "https://hackerone.com/graphql"
HACKERONE_REPORT_JSON_URL = "https://hackerone.com/reports/{report_id}.json"

HACKTIVITY_QUERY = """query HacktivitySearchQuery($queryString: String, $from: Int, $size: Int, $sort: SortInput) {
  search(index: CompleteHacktivityReportIndex, query_string: $queryString, from: $from, size: $size, sort: $sort) {
    total_count
    nodes {
      ... on HacktivityDocument {
        id
        severity_rating
        cve_ids
        cwe
        report {
          _id
          title
          disclosed_at
          url
        }
      }
    }
  }
}"""

_DEFAULT_HEADERS = {
    "User-Agent": "transformer-impl-cybersec-research/0.3 (defensive-nlp; polite-rate-limit)",
    "Accept": "application/json",
    "Content-Type": "application/json",
}


class HackerOnePublicFetcher:
    """Fetches recent publicly disclosed HackerOne reports and sanitizes them into JSONL."""

    def __init__(
        self,
        delay_seconds: float = 0.35,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.delay_seconds = max(0.0, float(delay_seconds))
        self.timeout = float(timeout)
        self._transport = transport
        self.last_stop_reason: str | None = None

    def _safe_json(self, resp: httpx.Response) -> dict[str, Any] | None:
        if resp.status_code in (403, 401):
            self.last_stop_reason = f"HTTP {resp.status_code} (access denied/gated)"
            return None
        if resp.status_code != 200:
            return None
        ctype = resp.headers.get("content-type", "").lower()
        if "json" not in ctype:
            self.last_stop_reason = f"Non-JSON content-type: {ctype}"
            return None
        try:
            data = resp.json()
            return data if isinstance(data, dict) else None
        except Exception:
            self.last_stop_reason = "Invalid JSON response"
            return None

    def list_disclosed_nodes(
        self,
        query_string: str = "disclosed:true",
        limit: int = 50,
        page_size: int = 25,
    ) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        offset = 0
        ps = max(1, min(int(page_size), 50))
        with httpx.Client(timeout=self.timeout, headers=_DEFAULT_HEADERS, transport=self._transport) as client:
            while len(nodes) < limit:
                batch_sz = min(ps, limit - len(nodes))
                payload = {
                    "operationName": "HacktivitySearchQuery",
                    "variables": {
                        "queryString": query_string,
                        "from": offset,
                        "size": batch_sz,
                        "sort": {"field": "latest_disclosable_activity_at", "direction": "DESC"},
                    },
                    "query": HACKTIVITY_QUERY,
                }
                resp = client.post(HACKERONE_GRAPHQL_URL, json=payload)
                data = self._safe_json(resp)
                if not data or data.get("errors"):
                    break
                search = (data.get("data") or {}).get("search") or {}
                page_nodes = search.get("nodes") or []
                if not page_nodes:
                    break
                nodes.extend(page_nodes)
                offset += len(page_nodes)
                if len(nodes) < limit and self.delay_seconds > 0:
                    time.sleep(self.delay_seconds)
        return nodes[:limit]

    def fetch_report_json(self, report_id: str, client: httpx.Client | None = None) -> dict[str, Any] | None:
        url = HACKERONE_REPORT_JSON_URL.format(report_id=str(report_id).strip())
        owns_client = client is None
        c = client or httpx.Client(timeout=self.timeout, headers=_DEFAULT_HEADERS, transport=self._transport)
        try:
            resp = c.get(url)
            if resp.status_code == 429:
                # Polite single backoff on HTTP 429
                time.sleep(max(1.0, self.delay_seconds * 4))
                resp = c.get(url)
            if resp.status_code == 429:
                self.last_stop_reason = "HTTP 429 (rate limited)"
                return None
            return self._safe_json(resp)
        finally:
            if owns_client:
                c.close()

    def fetch_and_sanitize(
        self,
        limit: int = 50,
        query_string: str = "disclosed:true",
        output_path: str | None = None,
        max_body_chars: int = 1000,
    ) -> tuple[list[dict[str, Any]], SanitizationReport]:
        report = SanitizationReport()
        nodes = self.list_disclosed_nodes(query_string=query_string, limit=limit)
        records: list[dict[str, Any]] = []

        with httpx.Client(timeout=self.timeout, headers=_DEFAULT_HEADERS, transport=self._transport) as client:
            for i, node in enumerate(nodes):
                if self.last_stop_reason:
                    break
                rep_meta = node.get("report") or {}
                rep_id = str(rep_meta.get("_id") or "").strip()
                if not rep_id:
                    continue
                if i > 0 and self.delay_seconds > 0:
                    time.sleep(self.delay_seconds)
                full_json = self.fetch_report_json(rep_id, client=client)
                if not full_json:
                    report.total_records += 1
                    report.filtered_out += 1
                    if self.last_stop_reason:
                        break
                    continue

                merged: dict[str, Any] = dict(full_json)
                if not merged.get("title") and rep_meta.get("title"):
                    merged["title"] = rep_meta["title"]
                if not merged.get("weakness") and node.get("cwe"):
                    merged["weakness"] = node["cwe"]
                if not merged.get("severity") and node.get("severity_rating"):
                    merged["severity"] = node["severity_rating"]
                if not merged.get("cve_ids") and node.get("cve_ids"):
                    merged["cve_ids"] = node["cve_ids"]

                report.total_records += 1
                sanitized, stats = sanitize_hackerone_record(merged, max_body_chars=max_body_chars)
                report.add_stats(stats)
                if sanitized is None:
                    report.filtered_out += 1
                    continue

                report.kept_records += 1
                prompt = (
                    f"User: Analyze this sanitized security report, identify the weakness/severity, "
                    f"and provide defensive remediation:\nTitle: {sanitized['title']}\n{sanitized['summary']}\nAssistant:\n"
                )
                response = (
                    f"CWE: {sanitized['cwe'] or 'Not specified'} | Severity: {sanitized['severity'] or 'Not specified'}"
                    + (f" (CVSS {sanitized['cvss']})" if sanitized["cvss"] else "")
                    + f"\nDefensive Remediation: {sanitized['remediation_hint']}"
                )
                records.append({
                    "report_id": rep_id,
                    "disclosed_at": rep_meta.get("disclosed_at") or full_json.get("disclosed_at") or "",
                    "title": sanitized["title"],
                    "cwe": sanitized["cwe"],
                    "severity": sanitized["severity"],
                    "cvss": sanitized["cvss"],
                    "cve_ids": sanitized["cve_ids"],
                    "text": sanitized["text"],
                    "prompt": prompt,
                    "response": response,
                })

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                for row in records:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  [HackerOneAPI] saved {len(records)} sanitized reports -> {output_path} ({report.summary()})")
            if self.last_stop_reason:
                print(f"  [HackerOneAPI] stopped early: {self.last_stop_reason}")
        return records, report
