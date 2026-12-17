"""Load the sample operations corpus and split it into passages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Passage:
    source_id: str
    title: str
    text: str


def load_corpus(docs_dir: Path) -> list[Passage]:
    passages: list[Passage] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = path.stem.replace("-", " ").title()
        for block in re.split(r"\n\s*\n", raw):
            text = " ".join(block.split())
            text = re.sub(r"^#+\s*", "", text)
            if len(text) < 40:
                continue
            passages.append(Passage(source_id=path.stem, title=title, text=text))
    if not passages:
        raise ValueError(f"No documents found in {docs_dir}")
    return passages
