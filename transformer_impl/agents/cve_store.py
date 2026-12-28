"""Local SQLite index for fast (<1ms) offline lookup of NVD CVE/CVSS/CWE records."""
import os
import random
import sqlite3
from typing import Any, Iterable

DEFAULT_CVE_DB_PATH = os.path.join("data", "cve_index.sqlite")


def _clean_field(val: Any) -> str:
    s = str(val if val is not None else "").strip()
    if s.lower() in ("none", "n/a", "nan", "null"):
        return ""
    return s


def _row_to_dict(row: tuple) -> dict[str, Any]:
    from transformer_impl.datasets.cyber_sanitizer import _CWE_REMEDIATION_HINTS

    cve_id, cvss_v3, cvss_v4, cvss_v2, severity, cwe_id, description = row
    cwe_norm = (cwe_id or "").strip().upper()
    score = cvss_v3 or cvss_v4 or cvss_v2 or ""
    try:
        score_val: Any = float(score) if score else ""
    except ValueError:
        score_val = score
    mitigation = _CWE_REMEDIATION_HINTS.get(
        cwe_norm,
        "Apply vendor security patches, validate untrusted inputs strictly, enforce least privilege, and monitor relevant telemetry.",
    )
    return {
        "found": True,
        "cve_id": cve_id,
        "cvss": score_val,
        "cvss_v3": cvss_v3,
        "cvss_v4": cvss_v4,
        "severity": (severity or "").upper(),
        "cwe": cwe_norm,
        "summary": description,
        "mitigation": mitigation,
    }


class CVEIndex:
    """Read-only SQLite wrapper over indexed NVD CVE/CVSS/CWE records."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or DEFAULT_CVE_DB_PATH

    def exists(self) -> bool:
        return bool(self.db_path and os.path.exists(self.db_path))

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)

    def count(self) -> int:
        if not self.exists():
            return 0
        with self._connect() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM cves")
            return int(cur.fetchone()[0])

    def lookup(self, cve_id: str) -> dict[str, Any] | None:
        if not self.exists():
            return None
        key = str(cve_id).strip().upper()
        if not key:
            return None
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT cve_id, cvss_v3, cvss_v4, cvss_v2, severity, cwe_id, description "
                "FROM cves WHERE cve_id = ?",
                (key,),
            )
            row = cur.fetchone()
        return _row_to_dict(row) if row else None

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not self.exists():
            return []
        q = f"%{str(query).strip()}%"
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT cve_id, cvss_v3, cvss_v4, cvss_v2, severity, cwe_id, description "
                "FROM cves WHERE cve_id LIKE ? OR cwe_id LIKE ? OR description LIKE ? LIMIT ?",
                (q, q, q, int(limit)),
            )
            rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]

    def sample(self, n: int = 200, seed: int = 42, require_cwe_and_cvss: bool = True) -> list[dict[str, Any]]:
        if not self.exists() or n <= 0:
            return []
        rng = random.Random(seed)
        with self._connect() as conn:
            max_id = conn.execute("SELECT MAX(rowid) FROM cves").fetchone()[0]
            if not max_id:
                return []
            target_ids = sorted(rng.sample(range(1, max_id + 1), k=min(max_id, n * 4)))
            results: list[dict[str, Any]] = []
            # Fetch in chunks to stay well under SQLite parameter limit
            for start in range(0, len(target_ids), 500):
                chunk = target_ids[start: start + 500]
                placeholders = ",".join("?" for _ in chunk)
                where_extra = " AND cwe_id != '' AND (cvss_v3 != '' OR cvss_v4 != '')" if require_cwe_and_cvss else ""
                sql = (
                    f"SELECT cve_id, cvss_v3, cvss_v4, cvss_v2, severity, cwe_id, description "
                    f"FROM cves WHERE rowid IN ({placeholders}){where_extra}"
                )
                for row in conn.execute(sql, chunk).fetchall():
                    results.append(_row_to_dict(row))
                    if len(results) >= n:
                        return results
            return results


def build_cve_sqlite_index(
    output_path: str = DEFAULT_CVE_DB_PATH,
    limit: int | None = None,
    batch_size: int = 5000,
    rows_iter: Iterable[dict[str, Any]] | None = None,
    sanitize: bool = True,
) -> dict[str, Any]:
    """Stream NVD CVE/CWE/CVSS records into an atomic indexed SQLite database."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tmp_path = output_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    if rows_iter is None:
        from datasets import load_dataset
        rows_iter = load_dataset("stasvinokur/cve-and-cwe-dataset-1999-2025", split="train", streaming=True)

    from transformer_impl.datasets.cyber_sanitizer import sanitize_security_text

    conn = sqlite3.connect(tmp_path)
    conn.execute("PRAGMA synchronous=OFF;")
    conn.execute("PRAGMA journal_mode=MEMORY;")
    conn.execute(
        """
        CREATE TABLE cves (
            cve_id TEXT PRIMARY KEY,
            cvss_v3 TEXT,
            cvss_v4 TEXT,
            cvss_v2 TEXT,
            severity TEXT,
            cwe_id TEXT,
            description TEXT
        )
        """
    )

    batch: list[tuple[str, str, str, str, str, str, str]] = []
    inserted = 0
    seen_limit = 0
    for row in rows_iter:
        cve_id = _clean_field(row.get("CVE-ID") or row.get("CVE_ID") or row.get("cve_id") or row.get("id")).upper()
        if not cve_id:
            continue
        desc = _clean_field(row.get("DESCRIPTION") or row.get("description") or row.get("summary"))
        if sanitize and desc:
            desc, _ = sanitize_security_text(desc)
        if len(desc) > 1000:
            desc = desc[:1000].rsplit(" ", 1)[0] + "..."
        cvss_v3 = _clean_field(row.get("CVSS-V3") or row.get("cvss_v3") or row.get("CVSS_V3_SCORE"))
        cvss_v4 = _clean_field(row.get("CVSS-V4") or row.get("cvss_v4"))
        cvss_v2 = _clean_field(row.get("CVSS-V2") or row.get("cvss_v2"))
        sev = _clean_field(row.get("SEVERITY") or row.get("severity")).upper()
        cwe = _clean_field(row.get("CWE-ID") or row.get("CWE_ID") or row.get("cwe_id")).upper()
        batch.append((cve_id, cvss_v3, cvss_v4, cvss_v2, sev, cwe, desc))
        seen_limit += 1

        if len(batch) >= batch_size:
            conn.executemany(
                "INSERT OR REPLACE INTO cves (cve_id, cvss_v3, cvss_v4, cvss_v2, severity, cwe_id, description) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                batch,
            )
            inserted += len(batch)
            batch.clear()
            if inserted % 50000 == 0:
                print(f"  [CVEIndex] indexed {inserted:,} CVEs...")

        if limit is not None and seen_limit >= limit:
            break

    if batch:
        conn.executemany(
            "INSERT OR REPLACE INTO cves (cve_id, cvss_v3, cvss_v4, cvss_v2, severity, cwe_id, description) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            batch,
        )
        inserted += len(batch)

    conn.execute("CREATE INDEX idx_cves_cwe ON cves(cwe_id)")
    conn.execute("CREATE INDEX idx_cves_sev ON cves(severity)")
    conn.commit()
    total_rows = int(conn.execute("SELECT COUNT(*) FROM cves").fetchone()[0])
    conn.close()

    os.replace(tmp_path, output_path)
    size_mb = os.path.getsize(output_path) / (1024 ** 2)
    print(f"  [CVEIndex] built {output_path}: {total_rows:,} unique CVEs ({size_mb:.1f} MB)")
    return {"path": output_path, "rows": total_rows, "size_mb": round(size_mb, 2)}
