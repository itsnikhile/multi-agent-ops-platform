"""Reviewer agent: scores worker output and blocks unsupported claims.

The checks are deterministic. Evidence coverage, citation count, and
whether the analysis math verified. Weak research evidence goes back
for one retry with a wider search. A claim whose source is not in the
worker evidence blocks the report.
"""

from __future__ import annotations

MIN_CITATIONS_FOR_REPORT = 2


def review(worker_results: dict, report: dict, needs_report: bool,
           retry_count: int) -> dict:
    scores: dict[str, float] = {}
    notes: list[str] = []

    research = worker_results.get("research")
    if research:
        scores["research"] = round(
            min(1.0, len(research.get("citations", []))
                / MIN_CITATIONS_FOR_REPORT), 2)
    data = worker_results.get("data")
    if data:
        scores["data"] = 1.0 if data.get("rows") else 0.0
    analysis = worker_results.get("analysis")
    if analysis and analysis.get("status") == "ok":
        scores["analysis"] = 1.0 if analysis.get("verified") else 0.5
        if not analysis.get("verified"):
            notes.append("Analysis totals did not verify against data rows.")

    evidence_sources: set[str] = set()
    for result in worker_results.values():
        evidence_sources.update(result.get("citations", []))
    unsupported = [claim for claim in report.get("claims", [])
                   if claim.get("source") not in evidence_sources]
    if unsupported:
        notes.append(f"Blocked {len(unsupported)} unsupported claim(s).")
        return {"verdict": "blocked", "scores": scores, "notes": notes,
                "unsupported_claims": unsupported}

    if (needs_report and research and retry_count < 1
            and len(research.get("citations", [])) < MIN_CITATIONS_FOR_REPORT):
        notes.append(
            "Research evidence covers only "
            f"{len(research.get('citations', []))} source(s). "
            "Sending it back for a wider search.")
        return {"verdict": "retry_research", "scores": scores, "notes": notes,
                "unsupported_claims": []}

    return {"verdict": "pass", "scores": scores, "notes": notes,
            "unsupported_claims": []}
