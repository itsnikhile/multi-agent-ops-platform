"""Hybrid retrieval: BM25 plus dense vectors, fused with reciprocal rank fusion.

The dense side uses a deterministic hashing embedding so the whole project
runs offline with no model download. It captures word overlap, not real
semantics, and the README says so. Swap in a real embedding model behind
the same interface for a production deployment.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from .corpus import Passage

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "our", "the", "to", "what", "when", "where", "who", "why", "with",
    "you", "your",
}

EMBED_DIM = 256


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def hashing_embedding(text: str) -> list[float]:
    """Deterministic bag of words embedding. Offline stand-in, not semantic."""
    vec = [0.0] * EMBED_DIM
    for token in tokenize(text):
        digest = hashlib.md5(token.encode()).digest()
        idx = int.from_bytes(digest[:2], "little") % EMBED_DIM
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class HybridIndex:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.tokens = [tokenize(p.text) for p in passages]
        self.embeddings = [hashing_embedding(p.text) for p in passages]
        self.avg_len = sum(len(t) for t in self.tokens) / max(len(self.tokens), 1)
        df: Counter[str] = Counter()
        for toks in self.tokens:
            df.update(set(toks))
        n = len(passages)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def _bm25_scores(self, query_terms: list[str]) -> list[float]:
        scores = []
        k1, b = 1.5, 0.75
        for toks in self.tokens:
            tf = Counter(toks)
            score = 0.0
            for term in query_terms:
                if term not in tf:
                    continue
                denom = tf[term] + k1 * (1 - b + b * len(toks) / self.avg_len)
                score += self.idf.get(term, 0.0) * tf[term] * (k1 + 1) / denom
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        terms = tokenize(query)
        bm25 = self._bm25_scores(terms)
        qvec = hashing_embedding(query)
        dense = [cosine(qvec, emb) for emb in self.embeddings]

        def ranks(scores: list[float]) -> dict[int, int]:
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            return {idx: rank + 1 for rank, idx in enumerate(order)}

        bm25_rank, dense_rank = ranks(bm25), ranks(dense)
        fused = []
        for i, passage in enumerate(self.passages):
            rrf = 1.0 / (60 + bm25_rank[i]) + 1.0 / (60 + dense_rank[i])
            overlap = (
                len(set(terms) & set(self.tokens[i])) / len(set(terms))
                if terms else 0.0
            )
            fused.append({
                "source_id": passage.source_id,
                "title": passage.title,
                "text": passage.text,
                "score": round(rrf, 6),
                "bm25": round(bm25[i], 4),
                "dense": round(dense[i], 4),
                "term_overlap": round(overlap, 4),
            })
        fused.sort(key=lambda r: -r["score"])
        return fused[:top_k]
