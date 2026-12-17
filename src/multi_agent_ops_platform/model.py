"""Model layer. The default fake model is deterministic and extractive.

Workers and the writer build output only from retrieved passages and
tool results, so every claim can be checked against evidence. Real
providers plug in behind the same interface through config, but they
need API keys and are not exercised in tests or CI.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .retrieval import tokenize


class Report(BaseModel):
    title: str
    body: str
    citations: list[str] = Field(default_factory=list)
    claims: list[dict] = Field(default_factory=list)
    refused: bool = False
    action_taken: str | None = None


def estimate_tokens(text: str) -> int:
    """Rough token estimate, about four characters per token."""
    return max(1, len(text) // 4)


def extract_sentences(task: str, passages: list[dict],
                      limit: int = 4) -> list[dict]:
    """Pick the sentences that overlap the task most, with their source."""
    def stem(word: str) -> str:
        return word[:6] if len(word) > 6 else word

    terms = {stem(word) for word in tokenize(task)}
    picked: list[tuple[int, str, str]] = []
    for rank, passage in enumerate(passages):
        for sentence in re.split(r"(?<=[.!?])\s+", passage["text"]):
            overlap = len(terms & {stem(w) for w in tokenize(sentence)})
            if overlap >= 1:
                # Prefer strong matches, then earlier passages.
                picked.append((overlap * 10 - rank, sentence.strip(),
                               passage["source_id"]))
    picked.sort(key=lambda item: -item[0])
    return [{"text": text, "source": source}
            for _, text, source in picked[:limit]]


class FakeModel:
    name = "fake-extractive"

    def compose_report(self, task: str, worker_results: dict) -> Report:
        """Draft a report from worker evidence only. Nothing else goes in."""
        sections: list[str] = []
        claims: list[dict] = []
        citations: set[str] = set()

        research = worker_results.get("research") or {}
        for item in research.get("evidence", []):
            citations.add(item["source"])
            claims.append({"text": item["text"], "source": item["source"]})
        if research.get("evidence"):
            lines = [f"- {item['text']} [{item['source']}]"
                     for item in research["evidence"]]
            sections.append("What the documents say:\n" + "\n".join(lines))

        data = worker_results.get("data") or {}
        if data.get("summary"):
            citations.add("database")
            claims.append({"text": data["summary"], "source": "database"})
            sections.append(f"What the data shows:\n- {data['summary']} [database]")

        analysis = worker_results.get("analysis") or {}
        if analysis.get("summary"):
            citations.add("database")
            claims.append({"text": analysis["summary"], "source": "database"})
            sections.append(f"Analysis:\n- {analysis['summary']} [database]")

        if not sections:
            return Report(
                title="No grounded report",
                body="That is outside the documents and data I can access, "
                     "so I will not guess.",
                refused=True,
            )
        return Report(
            title="Operations report",
            body="\n\n".join(sections),
            citations=sorted(citations),
            claims=claims,
        )


def get_model(provider: str):
    if provider == "fake":
        return FakeModel()
    raise RuntimeError(
        f"MODEL_PROVIDER={provider} is a config placeholder in this repo. "
        "It needs an API key and a provider client, and it is not tested "
        "here. Use MODEL_PROVIDER=fake for the offline demo."
    )
