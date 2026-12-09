"""Controlled 64K BM25 + TF-IDF RAG baseline.

The baseline runs over the *same* cleaned corpus as the full-context audit and
uses the *same* prompt instructions and the *same* deterministic verifier.  The
only difference is the context: instead of the complete multi-year archive, the
model sees the top-ranked chunks under a hard 64K-token budget.

This is the fair short-context control.  It cannot retrieve a clause that is
absent from a later filing, which is precisely the kind of evidence a removal
finding needs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .edgar import FilingManifest
from .prompts import build_baseline_prompt
from .rag import (
    AUDIT_QUERIES,
    Chunk,
    HybridRetriever,
    build_retrieved_context,
    chunk_filings,
    tokenize,
)
from .savant import (
    DEFAULT_OPENCODE_MODEL,
    SavantResponse,
    call_savant,
    count_o200k_tokens,
    extract_json_payload,
)
from .verify import VerificationReport, verify_findings

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "company",
    "filing",
    "fiscal",
    "for",
    "from",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "with",
    "year",
    "years",
}


@dataclass
class BaselineResult:
    backend: str
    model: str
    budget_tokens: int
    context_tokens: int
    context_chars: int
    chunks_total: int
    retrieved_chunks: int
    queries: list[str]
    context_text: str
    prompt_sha256: str
    elapsed_s: float
    input_tokens: int
    output_tokens: int
    findings_payload: dict[str, Any]
    verification: dict[str, Any]
    replay_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "budget_tokens": self.budget_tokens,
            "context_tokens": self.context_tokens,
            "context_chars": self.context_chars,
            "chunks_total": self.chunks_total,
            "retrieved_chunks": self.retrieved_chunks,
            "queries": list(self.queries),
            "context_text": self.context_text,
            "prompt_sha256": self.prompt_sha256,
            "elapsed_s": self.elapsed_s,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "findings_payload": self.findings_payload,
            "verification": self.verification,
            "replay_path": self.replay_path,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path


def build_baseline_context(
    manifest: FilingManifest,
    *,
    budget_tokens: int = 64_000,
    queries: Sequence[str] | None = None,
    chunk_chars: int = 6000,
    overlap_chars: int = 600,
) -> tuple[str, list[Chunk], list[tuple[Chunk, float]], HybridRetriever]:
    """Build the 64K retrieved context for the baseline audit."""

    chunks = chunk_filings(
        manifest.filings,
        chunk_chars=chunk_chars,
        overlap_chars=overlap_chars,
    )
    retriever = HybridRetriever(chunks)
    results = retriever.retrieve_budget(
        list(queries or AUDIT_QUERIES), budget_tokens=budget_tokens
    )
    context = build_retrieved_context(results, budget_tokens=budget_tokens)
    return context, chunks, results, retriever


def run_baseline(
    manifest: FilingManifest,
    *,
    backend: str = "replay",
    replay_path: str | Path | None = None,
    model: str | None = None,
    budget_tokens: int = 64_000,
    queries: Sequence[str] | None = None,
    timeout_s: int = 900,
    max_retries: int = 2,
    allow_paid: bool = False,
    chunk_chars: int = 6000,
    overlap_chars: int = 600,
) -> BaselineResult:
    """Run the 64K retrieval baseline with the same prompt and verifier."""

    context, chunks, results, _ = build_baseline_context(
        manifest,
        budget_tokens=budget_tokens,
        queries=queries,
        chunk_chars=chunk_chars,
        overlap_chars=overlap_chars,
    )
    prompt = build_baseline_prompt(manifest, context)
    response: SavantResponse = call_savant(
        prompt,
        backend=backend,
        model=model or (DEFAULT_OPENCODE_MODEL if backend == "opencode" else None),
        replay_path=replay_path,
        timeout_s=timeout_s,
        max_retries=max_retries,
        allow_paid=allow_paid,
        meta={
            "baseline": "rag_64k",
            "budget_tokens": budget_tokens,
            "retrieved_chunks": len(results),
            "chunks_total": len(chunks),
        },
    )
    payload = extract_json_payload(response.text)
    if not isinstance(payload, dict):
        payload = {"company_arc": {}, "findings": payload}
    context_tokens = count_o200k_tokens(context)
    verification = verify_findings(
        payload,
        manifest,
        meta={
            "request_tokens": response.prompt_o200k_tokens,
            "context_tokens": context_tokens,
            "elapsed_s": response.elapsed_s,
            "backend": response.backend,
            "model": response.model,
            "retrieved_chunks": len(results),
        },
    )

    return BaselineResult(
        backend=response.backend,
        model=response.model,
        budget_tokens=budget_tokens,
        context_tokens=context_tokens,
        context_chars=len(context),
        chunks_total=len(chunks),
        retrieved_chunks=len(results),
        queries=list(queries or AUDIT_QUERIES),
        context_text=context,
        prompt_sha256=response.prompt_sha256,
        elapsed_s=response.elapsed_s,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        findings_payload=payload,
        verification=verification.to_dict(),
        replay_path=str(replay_path or ""),
    )


def _report_dict(report: VerificationReport | dict[str, Any]) -> dict[str, Any]:
    if isinstance(report, VerificationReport):
        return report.to_dict()
    return report


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in tokenize(text or "")
        if len(token) > 2 and token not in _STOPWORDS
    }


def _finding_matches(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("category") != right.get("category"):
        return False
    left_tokens = _content_tokens(
        f"{left.get('topic', '')} {left.get('title', '')}"
    )
    right_tokens = _content_tokens(
        f"{right.get('topic', '')} {right.get('title', '')}"
    )
    if not left_tokens or not right_tokens:
        return False
    overlap = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    jaccard = overlap / union if union else 0.0
    if jaccard >= 0.45:
        return True
    # Short titles often share a single distinctive noun phrase.
    if overlap >= 2 and overlap / min(len(left_tokens), len(right_tokens)) >= 0.6:
        return True
    return False


def _summary(
    report: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stats = report.get("stats", {}) or {}
    summary = {
        "findings_total": int(stats.get("findings_total", 0)),
        "findings_verified": int(stats.get("findings_verified", 0)),
        "verified_rate": float(stats.get("verified_rate", 0.0)),
        "evidence_total": int(stats.get("evidence_total", 0)),
        "evidence_exact": int(stats.get("evidence_exact", 0)),
        "evidence_normalized": int(stats.get("evidence_normalized", 0)),
        "evidence_substring_anchor": int(
            stats.get("evidence_substring_anchor", 0)
        ),
        "evidence_missing": int(stats.get("evidence_missing", 0)),
        "quote_accuracy": float(stats.get("quote_accuracy", 0.0)),
        "hallucinated_quote_rate": float(
            stats.get("hallucinated_quote_rate", 0.0)
        ),
        "cross_form_findings": int(stats.get("cross_form_findings", 0)),
        "max_year_span": int(stats.get("max_year_span", 0)),
        "filings_count": int(stats.get("filings_count", 0)),
        "tokens_in_request": int(
            stats.get(
                "request_tokens",
                stats.get("packed_tokens", stats.get("total_tokens", 0)),
            )
        ),
        "context_tokens": int(stats.get("context_tokens", 0)),
        "elapsed_s": float(stats.get("elapsed_s", 0.0)),
        "findings": report.get("findings", []),
    }
    if extra:
        summary.update(extra)
    return summary


def compare_reports(
    full_report: VerificationReport | dict[str, Any],
    baseline_report: VerificationReport | dict[str, Any],
    *,
    full_meta: dict[str, Any] | None = None,
    baseline_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Side-by-side comparison of the full-context run and the 64K RAG run."""

    full = _report_dict(full_report)
    baseline = _report_dict(baseline_report)
    full_findings = [
        finding
        for finding in full.get("findings", [])
        if finding.get("verified")
    ]
    baseline_findings = [
        finding
        for finding in baseline.get("findings", [])
        if finding.get("verified")
    ]

    matched_baseline_ids: set[str] = set()
    matched_full_ids: list[str] = []
    missed_full_ids: list[str] = []
    for full_finding in full_findings:
        match = None
        for baseline_finding in baseline_findings:
            if baseline_finding.get("id") in matched_baseline_ids:
                continue
            if _finding_matches(full_finding, baseline_finding):
                match = baseline_finding
                break
        if match is None:
            missed_full_ids.append(str(full_finding.get("id", "")))
        else:
            matched_baseline_ids.add(str(match.get("id", "")))
            matched_full_ids.append(str(full_finding.get("id", "")))

    recall = (
        len(matched_full_ids) / len(full_findings) if full_findings else 0.0
    )
    precision = (
        len(matched_baseline_ids) / len(baseline_findings)
        if baseline_findings
        else 0.0
    )
    full_cross_form = {
        str(finding.get("id", ""))
        for finding in full_findings
        if finding.get("cross_form")
    }
    baseline_cross_form = {
        str(finding.get("id", ""))
        for finding in baseline_findings
        if finding.get("cross_form")
    }
    cross_form_matched = sum(
        1 for full_id in matched_full_ids if full_id in full_cross_form
    )

    full_summary = _summary(full, extra=full_meta)
    baseline_summary = _summary(baseline, extra=baseline_meta)
    return {
        "savant_full": full_summary,
        "rag_64k": baseline_summary,
        "delta": {
            "findings_verified": (
                full_summary["findings_verified"]
                - baseline_summary["findings_verified"]
            ),
            "quote_accuracy": round(
                full_summary["quote_accuracy"]
                - baseline_summary["quote_accuracy"],
                4,
            ),
            "cross_form_findings": (
                full_summary["cross_form_findings"]
                - baseline_summary["cross_form_findings"]
            ),
            "max_year_span": (
                full_summary["max_year_span"]
                - baseline_summary["max_year_span"]
            ),
        },
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "cross_form_recall": round(
            cross_form_matched / len(full_cross_form), 4
        )
        if full_cross_form
        else 0.0,
        "matched_finding_ids": matched_full_ids,
        "missed_finding_ids": missed_full_ids,
        "full_verified_findings": len(full_findings),
        "baseline_verified_findings": len(baseline_findings),
        "baseline_cross_form_findings": len(baseline_cross_form),
        "generated_utc": full.get("generated_utc", ""),
    }


def load_report(path: str | Path) -> dict[str, Any]:
    """Load a verification report or a saved baseline result."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "verification" in data:
        return data["verification"]
    return data


__all__ = [
    "BaselineResult",
    "build_baseline_context",
    "compare_reports",
    "load_report",
    "run_baseline",
]
