"""Pure-Python BM25 + TF-IDF hybrid retrieval for the controlled RAG baseline.

The retriever runs over the *exact same* cleaned SEC corpus that is packed for
the full-context Savant request.  It uses no external search service, no
embeddings and no network, so rankings are deterministic and reproducible.

The baseline is intentionally simple: standard BM25 (k1=1.5, b=0.75) fused
with TF-IDF cosine similarity (65% / 35%), then a hard 64K-token context
budget.  This is a strong, fair "short-context model with retrieval" control
for the long-context claim.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:-]{1,}")

# Institutional audit queries used for the 64K retrieval baseline.  They mirror
# the four finding families the full-context audit is asked to investigate.
AUDIT_QUERIES: tuple[str, ...] = (
    "risk factor language change removal reworded risk factors",
    "delivery schedule aircraft deliveries production rate commitment",
    "guidance outlook forecast expected deliveries revenue target",
    "quantified target goal commitment progress revised target",
    "legal proceedings litigation regulatory investigation",
    "contingency loss contingency commitments guarantees",
    "executive compensation bonus incentive cash bonus award",
    "compensation discussion and analysis pay for performance",
    "safety quality regulatory certification compliance",
    "segment reporting segment revenue operating margin definition",
    "impairment restructuring charges goodwill intangible asset",
    "non-GAAP metric definition reconciliation core operating earnings",
    "accounting policy change revision estimate assumption",
    "annual incentive plan performance metric safety modifier",
    "proxy statement named executive officers compensation table",
    "capital return share repurchase dividend liquidity",
)


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    char_start: int
    char_end: int
    approx_tokens: int


def chunk_text(
    text: str,
    *,
    source: str = "corpus",
    chunk_chars: int = 6000,
    overlap_chars: int = 600,
) -> list[Chunk]:
    """Split text into overlapping line-aligned chunks."""

    if not text:
        return []
    chunks: list[Chunk] = []
    n = len(text)
    pos = 0
    idx = 0
    step = max(1, chunk_chars - overlap_chars)
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            nl = text.rfind("\n", pos + step // 2, end)
            if nl != -1 and nl > pos:
                end = nl + 1
        segment = text[pos:end]
        chunks.append(
            Chunk(
                chunk_id=f"{source}#c{idx:05d}",
                source=source,
                text=segment,
                char_start=pos,
                char_end=end,
                approx_tokens=max(1, len(segment) // 4),
            )
        )
        idx += 1
        if end >= n:
            break
        pos = max(pos + 1, end - overlap_chars)
    return chunks


def estimate_tokens(text: str) -> int:
    """Fast token estimate used only for retrieval budgeting."""

    return max(1, len(text) // 4)


class HybridRetriever:
    """BM25 + TF-IDF cosine hybrid scorer over chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        for ch in chunks:
            toks = tokenize(ch.text)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                self.df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }
        self.doc_norms: list[float] = []
        for tf in self.doc_tfs:
            sq = 0.0
            for term, cnt in tf.items():
                w = (1.0 + math.log(cnt)) * self.idf.get(term, 0.0)
                sq += w * w
            self.doc_norms.append(math.sqrt(sq) if sq > 0 else 1.0)

    def score_query(self, query: str) -> list[float]:
        q_toks = tokenize(query)
        if not q_toks or not self.chunks:
            return [0.0] * len(self.chunks)
        q_tf = Counter(q_toks)
        q_weights: dict[str, float] = {}
        q_sq = 0.0
        for term, cnt in q_tf.items():
            idf = self.idf.get(term, 0.0)
            if idf <= 0:
                continue
            w = (1.0 + math.log(cnt)) * idf
            q_weights[term] = w
            q_sq += w * w
        q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0

        bm25_scores = [0.0] * self.n_docs
        cos_scores = [0.0] * self.n_docs

        for i, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[i]
            bm25 = 0.0
            dot = 0.0
            for term, qw in q_weights.items():
                cnt = tf.get(term, 0)
                if cnt <= 0:
                    continue
                idf = self.idf[term]
                denom = cnt + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                bm25 += idf * (cnt * (self.k1 + 1.0)) / denom
                dw = (1.0 + math.log(cnt)) * idf
                dot += qw * dw
            bm25_scores[i] = bm25
            cos_scores[i] = dot / (q_norm * self.doc_norms[i])

        max_bm25 = max(bm25_scores) or 1.0
        max_cos = max(cos_scores) or 1.0
        return [
            0.65 * (bm25_scores[i] / max_bm25)
            + 0.35 * (cos_scores[i] / max_cos)
            for i in range(self.n_docs)
        ]

    def retrieve_budget(
        self,
        queries: Sequence[str],
        *,
        budget_tokens: int = 64_000,
    ) -> list[tuple[Chunk, float]]:
        """Rank chunks across queries and pack up to ``budget_tokens``."""

        if not self.chunks:
            return []
        combined = [0.0] * self.n_docs
        for q in queries:
            scores = self.score_query(q)
            for i, s in enumerate(scores):
                if s > combined[i]:
                    combined[i] = s

        order = sorted(range(self.n_docs), key=lambda i: combined[i], reverse=True)
        selected: list[tuple[int, Chunk, float]] = []
        used_tokens = 0
        for idx in order:
            ch = self.chunks[idx]
            if used_tokens + ch.approx_tokens > budget_tokens and selected:
                continue
            selected.append((idx, ch, combined[idx]))
            used_tokens += ch.approx_tokens
            if used_tokens >= budget_tokens:
                break

        # Restore document order so the model reads the excerpts chronologically.
        selected.sort(key=lambda item: item[0])
        return [(ch, score) for _, ch, score in selected]

    def top_k(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        scores = self.score_query(query)
        order = sorted(range(self.n_docs), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], scores[i]) for i in order]


def chunk_filings(
    filings: Iterable[Any],
    *,
    chunk_chars: int = 6000,
    overlap_chars: int = 600,
) -> list[Chunk]:
    """Chunk every filing, preserving its stable ``filing_id`` as the source."""

    chunks: list[Chunk] = []
    for filing in filings:
        filing_id = str(getattr(filing, "filing_id", "unknown"))
        form = str(getattr(filing, "form", ""))
        filing_date = str(getattr(filing, "filing_date", ""))
        fiscal_year = getattr(filing, "fiscal_year", "")
        paragraphs = getattr(filing, "paragraphs", None) or []
        body = "\n".join(paragraphs) if paragraphs else str(getattr(filing, "text", ""))
        header = (
            f"[{filing_id}] form={form} filed={filing_date} "
            f"fiscal_year={fiscal_year}\n"
        )
        chunks.extend(
            chunk_text(
                header + body,
                source=filing_id,
                chunk_chars=chunk_chars,
                overlap_chars=overlap_chars,
            )
        )
    return chunks


def build_retrieved_context(
    results: Sequence[tuple[Chunk, float]],
    *,
    budget_tokens: int = 64_000,
) -> str:
    """Render retrieved chunks as a compact, source-labelled context block."""

    lines: list[str] = [
        f'<retrieved_chunks budget_tokens="{int(budget_tokens)}" '
        f'chunks="{len(results)}">'
    ]
    for rank, (chunk, score) in enumerate(results, start=1):
        lines.append(
            f'<chunk rank="{rank}" filing_id="{chunk.source}" '
            f'score="{score:.4f}" chunk_id="{chunk.chunk_id}">'
        )
        lines.append(chunk.text.strip())
        lines.append("</chunk>")
    lines.append("</retrieved_chunks>")
    return "\n".join(lines)


def retrieve_for_audit(
    filings: Iterable[Any],
    *,
    budget_tokens: int = 64_000,
    queries: Sequence[str] | None = None,
    chunk_chars: int = 6000,
    overlap_chars: int = 600,
) -> tuple[str, list[Chunk], list[tuple[Chunk, float]]]:
    """Build the controlled 64K RAG context for the audit prompt."""

    chunks = chunk_filings(
        filings, chunk_chars=chunk_chars, overlap_chars=overlap_chars
    )
    retriever = HybridRetriever(chunks)
    results = retriever.retrieve_budget(
        list(queries or AUDIT_QUERIES), budget_tokens=budget_tokens
    )
    context = build_retrieved_context(results, budget_tokens=budget_tokens)
    return context, chunks, results


__all__ = [
    "AUDIT_QUERIES",
    "Chunk",
    "HybridRetriever",
    "build_retrieved_context",
    "chunk_filings",
    "chunk_text",
    "estimate_tokens",
    "retrieve_for_audit",
    "tokenize",
]
