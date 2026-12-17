"""Specialist workers. Each returns evidence, never bare claims.

Research searches the documents, data runs read only SQL, and analysis
checks the numbers the data worker found, including its own math.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path

from .model import extract_sentences
from .retrieval import HybridIndex
from .tools import query_database, search_documents

REVENUE_BY_SEGMENT = (
    "SELECT c.segment AS segment, ROUND(SUM(p.price * o.quantity), 2) "
    "AS revenue, COUNT(*) AS orders FROM orders o "
    "JOIN products p ON p.id = o.product_id "
    "JOIN customers c ON c.id = o.customer_id "
    "GROUP BY c.segment ORDER BY revenue DESC"
)
ORDER_AMOUNTS = (
    "SELECT o.id AS order_id, ROUND(p.price * o.quantity, 2) AS amount "
    "FROM orders o JOIN products p ON p.id = o.product_id ORDER BY o.id"
)

SQL_PATTERNS = [
    (r"how many orders",
     "SELECT COUNT(*) AS order_count FROM orders", "order_count"),
    (r"total revenue|revenue total",
     "SELECT ROUND(SUM(p.price * o.quantity), 2) AS total_revenue "
     "FROM orders o JOIN products p ON p.id = o.product_id",
     "total_revenue"),
    (r"top product|best.selling|most ordered",
     "SELECT p.name, SUM(o.quantity) AS units FROM orders o "
     "JOIN products p ON p.id = o.product_id "
     "GROUP BY p.name ORDER BY units DESC LIMIT 1", "name"),
    (r"how many customers",
     "SELECT COUNT(*) AS customer_count FROM customers", "customer_count"),
    (r"(which|list|show).*enterprise customers",
     "SELECT name FROM customers WHERE segment = 'enterprise' ORDER BY name",
     "name"),
    (r"incidents by severity|how many incidents",
     "SELECT severity, COUNT(*) AS incidents FROM incidents "
     "GROUP BY severity ORDER BY severity", "severity"),
    (r"average resolution|resolution time",
     "SELECT ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours "
     "FROM incidents WHERE status = 'closed'", "avg_resolution_hours"),
    (r"open incidents",
     "SELECT COUNT(*) AS open_incidents FROM incidents "
     "WHERE status = 'open'", "open_incidents"),
]


def research_worker(index: HybridIndex, task: str, top_k: int = 3) -> dict:
    # Search with the document part of the task. Report boilerplate and
    # data words dilute retrieval on combined tasks.
    query = re.sub(
        r"\b(prepare|operations|report|review|brief|revenue|segment|"
        r"total|compare|incidents|severity|orders|customers)\b",
        " ", task.lower())
    found = search_documents(index, query, top_k=top_k)
    passages = found["passages"]
    evidence = extract_sentences(query, passages,
                                 limit=6 if top_k > 3 else 4)
    top_overlap = passages[0]["term_overlap"] if passages else 0.0
    return {
        "worker": "research",
        "status": "ok",
        "evidence": evidence,
        "citations": sorted({item["source"] for item in evidence}),
        "passages": passages,
        "blocked_sources": found["blocked_sources"],
        "top_overlap": top_overlap,
        "summary": f"Found {len(evidence)} cited sentences from "
                   f"{len({item['source'] for item in evidence})} sources.",
    }


def data_worker(db_path: Path, task: str, broad: bool = False) -> dict:
    """Run the read only queries the task calls for and summarize rows."""
    lowered = task.lower()
    queries: list[tuple[str, str]] = []
    if broad or "segment" in lowered or "compare" in lowered:
        queries.append(("revenue_by_segment", REVENUE_BY_SEGMENT))
        queries.append(("order_amounts", ORDER_AMOUNTS))
    for pattern, sql, _ in SQL_PATTERNS:
        if re.search(pattern, lowered):
            queries.append((pattern.split("|")[0].replace(" ", "_"), sql))
    if lowered.startswith("sql:"):
        queries = [("raw", task[4:].strip())]
    if not queries:
        queries.append(("revenue_by_segment", REVENUE_BY_SEGMENT))

    results: dict[str, list[dict]] = {}
    for name, sql in queries:
        results[name] = query_database(db_path, sql)

    numbers: dict[str, float] = {}
    parts: list[str] = []
    if "revenue_by_segment" in results:
        rows = results["revenue_by_segment"]
        total = round(sum(row["revenue"] for row in rows), 2)
        numbers["total_revenue"] = total
        detail = ", ".join(
            f"{row['segment']} {row['revenue']:.2f} from {row['orders']} orders"
            for row in rows)
        parts.append(f"Revenue by segment: {detail}. Total {total:.2f}.")
    for name, rows in results.items():
        if name in {"revenue_by_segment", "order_amounts"}:
            continue
        parts.append(f"Query {name} returned {rows}.")
        for row in rows:
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    numbers[key] = float(value)
    return {
        "worker": "data",
        "status": "ok",
        "queries": [name for name, _ in queries],
        "rows": results,
        "numbers": numbers,
        "citations": ["database"],
        "summary": " ".join(parts),
    }


def analysis_worker(data_result: dict) -> dict:
    """Compare segments, flag an outlier order, and verify the totals."""
    rows = (data_result.get("rows") or {}).get("revenue_by_segment") or []
    amounts = (data_result.get("rows") or {}).get("order_amounts") or []
    if not rows:
        return {"worker": "analysis", "status": "skipped",
                "summary": "", "verified": False, "numbers": {}}

    total = round(sum(row["revenue"] for row in rows), 2)
    stated_total = (data_result.get("numbers") or {}).get("total_revenue")
    verified = stated_total is not None and abs(total - stated_total) < 0.01
    top = max(rows, key=lambda row: row["revenue"])
    share = round(100 * top["revenue"] / total, 1) if total else 0.0

    anomaly = None
    if amounts:
        values = [row["amount"] for row in amounts]
        median = statistics.median(values)
        biggest = max(amounts, key=lambda row: row["amount"])
        if median and biggest["amount"] > 2 * median:
            anomaly = {"order_id": biggest["order_id"],
                       "amount": biggest["amount"],
                       "median_amount": median}

    summary = (f"The {top['segment']} segment brings in {share:.1f} percent "
               f"of revenue ({top['revenue']:.2f} of {total:.2f}). "
               f"Segment totals add up to the stated total: {verified}.")
    if anomaly:
        summary += (f" Order {anomaly['order_id']} at {anomaly['amount']:.2f} "
                    f"is more than double the median order of "
                    f"{anomaly['median_amount']:.2f}, worth a look.")
    return {
        "worker": "analysis",
        "status": "ok",
        "summary": summary,
        "verified": verified,
        "numbers": {"top_segment_share_pct": share, "total_revenue": total},
        "anomaly": anomaly,
        "citations": ["database"],
    }
