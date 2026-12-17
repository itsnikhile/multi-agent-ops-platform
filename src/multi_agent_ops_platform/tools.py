"""Worker tools: document search, read only SQL, and approved writes."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .database import connect
from .guardrails import detect_injection
from .retrieval import HybridIndex

WRITE_KEYWORDS = {
    "insert", "update", "delete", "drop", "alter", "create", "replace",
    "truncate", "attach", "pragma", "vacuum", "reindex",
}


class ToolError(ValueError):
    pass


def search_documents(index: HybridIndex, query: str, top_k: int = 4) -> dict:
    """Search the corpus. Passages that look like injection are excluded."""
    results = index.search(query, top_k=top_k + 2)
    clean, blocked = [], []
    for result in results:
        if detect_injection(result["text"]):
            blocked.append(result["source_id"])
        else:
            clean.append(result)
    return {"passages": clean[:top_k], "blocked_sources": blocked}


def guard_sql(sql: str) -> str:
    """Allow one read only SELECT statement, nothing else."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ToolError("Empty SQL query.")
    if ";" in cleaned:
        raise ToolError("Multiple SQL statements are not allowed.")
    if "--" in cleaned or "/*" in cleaned:
        raise ToolError("SQL comments are not allowed.")
    first = cleaned.split(None, 1)[0].lower()
    if first not in {"select", "with"}:
        raise ToolError("Only SELECT queries are allowed on the read path.")
    words = set(re.findall(r"[a-z_]+", cleaned.lower()))
    bad = words & WRITE_KEYWORDS
    if bad:
        raise ToolError(f"Write keywords are not allowed: {sorted(bad)}")
    return cleaned


def query_database(db_path: Path, sql: str, limit: int = 50) -> list[dict]:
    safe_sql = guard_sql(sql)
    conn = connect(db_path)
    try:
        conn.execute("PRAGMA query_only = ON")
        rows = conn.execute(safe_sql).fetchmany(limit)
        return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise ToolError(f"SQL query failed: {exc}") from exc
    finally:
        conn.close()


def create_ticket(db_path: Path, title: str) -> dict:
    """Write action. The graph requires human approval before this runs."""
    title = title.strip()
    if not title:
        raise ToolError("Ticket title is empty.")
    conn = connect(db_path)
    try:
        cur = conn.execute("INSERT INTO tickets (title) VALUES (?)", (title,))
        conn.commit()
        return {"ticket_id": cur.lastrowid, "title": title, "status": "open"}
    finally:
        conn.close()


def save_report(db_path: Path, title: str, body: str) -> dict:
    """Write action. The graph requires human approval before this runs."""
    conn = connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO saved_reports (title, body) VALUES (?, ?)",
            (title.strip() or "Operations report", body))
        conn.commit()
        return {"report_id": cur.lastrowid, "title": title, "status": "saved"}
    finally:
        conn.close()
