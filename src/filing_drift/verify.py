"""Deterministic verification of every model citation against raw SEC text.

The verifier never trusts the model's counts.  It re-reads the cleaned filing
texts referenced by the manifest and, for every evidence item:

* checks that the ``filing_id`` exists;
* searches for the quoted text with an exact match, a normalized match
  (whitespace collapsed, smart punctuation folded, case-insensitive), or a
  longest-contiguous-word-run anchor covering at least 60% of the quote;
* records the exact character offset and a surrounding context snippet from
  the real filing;
* attaches the accession number, filing date, and canonical ``sec.gov`` URL;
* computes word-level diffs between the earliest and latest verified quotes.

Finding-level metrics (``year_span``, ``filings_spanned``, ``cross_form``,
``verified``) and aggregate statistics are computed mechanically from those
checks.  A quote that cannot be located is counted as missing; it never becomes
a verified citation.
"""

from __future__ import annotations

import dataclasses
import html as html_lib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Sequence

from .edgar import Filing, FilingManifest

FORM_ORDER = {"10-K": 0, "DEF 14A": 1}

_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2012": "-",
        "\u2011": "-",
        "\u2010": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\u00ad": "",
        "\ufeff": "",
    }
)

WORD_RE = re.compile(r"[A-Za-z0-9]+")
MAX_ANCHOR_POSITIONS = 400
ANCHOR_THRESHOLD = 0.60


def _normalized_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize text and keep a map from every normalized char to the source.

    This is the same folding used by :func:`normalize_quote`: NFKC, smart
    punctuation to ASCII, whitespace collapsed, lower-cased.  The returned
    index list lets the verifier report an exact character offset in the raw
    filing even for a normalized match.
    """

    chars: list[str] = []
    source_indices: list[int] = []
    previous_was_space = False
    for source_index, char in enumerate(text):
        replacement = unicodedata.normalize("NFKC", char)
        replacement = replacement.translate(_PUNCT_TRANSLATION)
        if not replacement:
            continue
        for piece in replacement:
            if piece.isspace():
                if not previous_was_space:
                    chars.append(" ")
                    source_indices.append(source_index)
                    previous_was_space = True
            else:
                chars.append(piece.lower())
                source_indices.append(source_index)
                previous_was_space = False

    while chars and chars[-1] == " ":
        chars.pop()
        source_indices.pop()
    start = 0
    while start < len(chars) and chars[start] == " ":
        start += 1
    return "".join(chars[start:]), source_indices[start:]


def normalize_quote(text: str) -> str:
    return _normalized_with_map(text or "")[0]


def _word_index(text: str) -> tuple[list[str], dict[str, list[int]], list[int], list[int]]:
    words: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    positions: dict[str, list[int]] = {}
    for match in WORD_RE.finditer(text):
        word = match.group(0).lower()
        idx = len(words)
        words.append(word)
        starts.append(match.start())
        ends.append(match.end())
        positions.setdefault(word, []).append(idx)
    return words, positions, starts, ends


def _longest_word_run(
    quote_words: Sequence[str],
    raw_words: Sequence[str],
    raw_positions: dict[str, list[int]],
) -> tuple[int, int, int]:
    """Return ``(run_length, raw_start_index, quote_start_index)``."""

    if not quote_words or not raw_words:
        return 0, 0, 0
    best = (0, 0, 0)
    for quote_idx, word in enumerate(quote_words):
        positions = raw_positions.get(word, [])
        if not positions:
            continue
        if len(positions) > MAX_ANCHOR_POSITIONS:
            step = max(1, len(positions) // MAX_ANCHOR_POSITIONS)
            positions = positions[::step][:MAX_ANCHOR_POSITIONS]
        for raw_idx in positions:
            back = 0
            while (
                quote_idx - back - 1 >= 0
                and raw_idx - back - 1 >= 0
                and quote_words[quote_idx - back - 1]
                == raw_words[raw_idx - back - 1]
            ):
                back += 1
            forward = 0
            while (
                quote_idx + forward + 1 < len(quote_words)
                and raw_idx + forward + 1 < len(raw_words)
                and quote_words[quote_idx + forward + 1]
                == raw_words[raw_idx + forward + 1]
            ):
                forward += 1
            run_length = back + forward + 1
            run_raw_start = raw_idx - back
            run_quote_start = quote_idx - back
            if run_length > best[0] or (
                run_length == best[0] and run_raw_start < best[1]
            ):
                best = (run_length, run_raw_start, run_quote_start)
    return best


def _paragraph_id_at(text: str, offset: int | None) -> str:
    if offset is None:
        return ""
    line_start = 0
    for index, line in enumerate(text.split("\n")):
        line_end = line_start + len(line)
        if line_start <= offset <= line_end:
            return f"P{index + 1:04d}"
        line_start = line_end + 1
    return ""


def _context_snippet(text: str, offset: int | None, quote_length: int = 0) -> str:
    if offset is None:
        return ""
    padding = 180
    start = max(0, offset - padding)
    end = min(len(text), offset + max(quote_length, 1) + padding)
    snippet = re.sub(r"\s+", " ", text[start:end]).strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def word_diff_tokens(earlier: str, later: str) -> dict[str, Any]:
    """Word-level diff tokens suitable for inline HTML highlighting."""

    earlier_words = (earlier or "").split()
    later_words = (later or "").split()
    matcher = SequenceMatcher(None, earlier_words, later_words, autojunk=False)
    tokens: list[dict[str, str]] = []
    inserted = deleted = equal = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            text = " ".join(earlier_words[i1:i2])
            if text:
                tokens.append({"op": "equal", "text": text})
                equal += len(earlier_words[i1:i2])
        elif tag == "delete":
            text = " ".join(earlier_words[i1:i2])
            if text:
                tokens.append({"op": "delete", "text": text})
                deleted += len(earlier_words[i1:i2])
        elif tag == "insert":
            text = " ".join(later_words[j1:j2])
            if text:
                tokens.append({"op": "insert", "text": text})
                inserted += len(later_words[j1:j2])
        elif tag == "replace":
            deleted_text = " ".join(earlier_words[i1:i2])
            inserted_text = " ".join(later_words[j1:j2])
            if deleted_text:
                tokens.append({"op": "delete", "text": deleted_text})
                deleted += len(earlier_words[i1:i2])
            if inserted_text:
                tokens.append({"op": "insert", "text": inserted_text})
                inserted += len(later_words[j1:j2])
    return {
        "from_text": earlier,
        "to_text": later,
        "tokens": tokens,
        "stats": {
            "inserted_words": inserted,
            "deleted_words": deleted,
            "equal_words": equal,
        },
    }


@dataclass
class EvidenceCheck:
    index: int
    filing_id: str
    form: str = ""
    fiscal_year: int = 0
    section: str = ""
    para_id: str = ""
    quote: str = ""
    status_label: str = ""
    filing_exists: bool = False
    match_type: str = "missing"
    char_offset: int | None = None
    sec_url: str = ""
    accession: str = ""
    filing_date: str = ""
    context_snippet: str = ""
    matched_text: str = ""
    anchor_ratio: float = 0.0
    quote_length: int = 0
    derived_para_id: str = ""
    para_id_matches: bool | None = None
    verified: bool = False
    exact_or_normalized: bool = False
    diff_vs_previous: dict[str, Any] | None = None


@dataclass
class FindingCheck:
    id: str
    category: str
    severity: str
    title: str
    topic: str
    explanation: str
    factual_summary: str
    evidence: list[EvidenceCheck] = field(default_factory=list)
    year_span: int = 0
    filings_spanned: int = 0
    cross_form: bool = False
    verified: bool = False
    match_counts: dict[str, int] = field(default_factory=dict)
    earliest_quote: str = ""
    latest_quote: str = ""
    start_year: int | None = None
    end_year: int | None = None
    word_diff: dict[str, Any] | None = None


@dataclass
class VerificationReport:
    company: str = ""
    ticker: str = ""
    years_covered: list[int] = field(default_factory=list)
    generated_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    findings: list[FindingCheck] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    manifest_summary: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # Convenience mapping-style access so callers can treat the report as the
    # JSON object that is written to disk.
    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self) -> Iterable[str]:
        return self.to_dict().keys()


def _load_corpus(
    manifest: FilingManifest,
    base_dir: str | Path | None,
) -> dict[str, str]:
    base = Path(base_dir) if base_dir is not None else Path(manifest.base_dir or ".")
    corpus: dict[str, str] = {}
    for filing in manifest.filings:
        text = ""
        if filing.text_file:
            path = base / filing.text_file
            if path.exists():
                text = path.read_text(encoding="utf-8")
        if not text and filing.paragraphs:
            text = "\n".join(filing.paragraphs)
        corpus[filing.filing_id] = text
    return corpus


def _verify_quote(
    text: str,
    quote: str,
    word_index_cache: dict[str, Any],
) -> tuple[str, int | None, str, float]:
    quote = (quote or "").strip()
    if not quote or not text:
        return "missing", None, "", 0.0

    exact_offset = text.find(quote)
    if exact_offset >= 0:
        return "exact", exact_offset, quote, 1.0

    cached_normalized = word_index_cache.get("normalized")
    if cached_normalized is None:
        cached_normalized = _normalized_with_map(text)
        word_index_cache["normalized"] = cached_normalized
    normalized_text, mapping = cached_normalized
    normalized_quote = normalize_quote(quote)
    if normalized_quote:
        pos = normalized_text.find(normalized_quote)
        if pos >= 0:
            start = mapping[pos]
            end = mapping[pos + len(normalized_quote) - 1] + 1
            return "normalized", start, text[start:end], 1.0

    quote_words = [match.group(0).lower() for match in WORD_RE.finditer(quote)]
    if len(quote_words) < 2:
        return "missing", None, "", 0.0
    if "index" not in word_index_cache:
        word_index_cache["index"] = _word_index(text)
    raw_words, raw_positions, starts, ends = word_index_cache["index"]
    run_length, raw_start, _ = _longest_word_run(
        quote_words, raw_words, raw_positions
    )
    ratio = run_length / len(quote_words) if quote_words else 0.0
    if run_length and ratio >= ANCHOR_THRESHOLD:
        start = starts[raw_start]
        end = ends[raw_start + run_length - 1]
        return "substring_anchor", start, text[start:end], ratio
    return "missing", None, "", ratio


def _extract_findings(payload: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if isinstance(payload, dict):
        arc = payload.get("company_arc") or {}
        findings = payload.get("findings") or []
        return (arc if isinstance(arc, dict) else {}), [
            finding for finding in findings if isinstance(finding, dict)
        ]
    if isinstance(payload, list):
        return {}, [finding for finding in payload if isinstance(finding, dict)]
    raise ValueError("Findings payload must be a JSON object or list.")


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def verify_findings(
    payload: Any,
    manifest: FilingManifest,
    *,
    base_dir: str | Path | None = None,
    meta: dict[str, Any] | None = None,
) -> VerificationReport:
    """Verify a findings payload against the manifest's cleaned filing texts."""

    company_arc, raw_findings = _extract_findings(payload)
    corpus = _load_corpus(manifest, base_dir)
    by_id: dict[str, Filing] = {f.filing_id: f for f in manifest.filings}
    word_index_cache: dict[str, dict[str, Any]] = {fid: {} for fid in by_id}

    finding_checks: list[FindingCheck] = []
    for finding_index, raw_finding in enumerate(raw_findings):
        raw_evidence = raw_finding.get("evidence") or []
        if isinstance(raw_evidence, dict):
            raw_evidence = [raw_evidence]
        checks: list[EvidenceCheck] = []

        for evidence_index, raw_evidence_item in enumerate(raw_evidence):
            if not isinstance(raw_evidence_item, dict):
                continue
            filing_id = str(raw_evidence_item.get("filing_id", "")).strip()
            filing = by_id.get(filing_id)
            text = corpus.get(filing_id, "")
            quote = str(raw_evidence_item.get("quote", "") or "").strip()
            match_type, offset, matched_text, anchor_ratio = _verify_quote(
                text, quote, word_index_cache.setdefault(filing_id, {})
            )
            filing_exists = filing is not None
            claimed_para = (
                str(raw_evidence_item.get("para_id", "") or "")
                .strip()
                .strip("[]")
                .strip()
            )
            derived_para = _paragraph_id_at(text, offset)
            para_matches: bool | None = None
            if claimed_para:
                para_matches = bool(derived_para and claimed_para == derived_para)

            evidence_check = EvidenceCheck(
                index=evidence_index,
                filing_id=filing_id,
                form=str(
                    filing.form
                    if filing
                    else (raw_evidence_item.get("form", "") or "")
                ),
                fiscal_year=(
                    filing.fiscal_year
                    if filing and filing.fiscal_year
                    else _as_int(raw_evidence_item.get("fiscal_year"), 0)
                ),
                section=str(raw_evidence_item.get("section", "") or ""),
                para_id=claimed_para,
                quote=quote,
                status_label=str(raw_evidence_item.get("status_label", "") or ""),
                filing_exists=filing_exists,
                match_type=match_type,
                char_offset=offset,
                sec_url=filing.url if filing else "",
                accession=filing.accession if filing else "",
                filing_date=filing.filing_date if filing else "",
                context_snippet=_context_snippet(
                    text, offset, max(len(quote), len(matched_text))
                ),
                matched_text=matched_text,
                anchor_ratio=round(anchor_ratio, 4),
                quote_length=len(quote),
                derived_para_id=derived_para,
                para_id_matches=para_matches,
                verified=match_type in {"exact", "normalized", "substring_anchor"},
                exact_or_normalized=match_type in {"exact", "normalized"},
            )
            checks.append(evidence_check)

        # Chronological order for the UI and for word-level diffs.
        checks.sort(
            key=lambda check: (
                check.fiscal_year,
                check.filing_date,
                FORM_ORDER.get(check.form, 9),
                check.index,
            )
        )

        valid_checks = [
            check
            for check in checks
            if check.filing_exists and check.match_type != "missing"
        ]
        for check_index, check in enumerate(checks):
            if check_index == 0:
                check.diff_vs_previous = None
            else:
                previous = checks[check_index - 1]
                if (
                    previous.match_type != "missing"
                    and check.match_type != "missing"
                ):
                    check.diff_vs_previous = word_diff_tokens(
                        previous.quote, check.quote
                    )
                else:
                    check.diff_vs_previous = None

        years = [check.fiscal_year for check in valid_checks if check.fiscal_year]
        forms = {check.form for check in valid_checks if check.form}
        match_counts = Counter(check.match_type for check in checks)
        exact_or_normalized = sum(
            1 for check in checks if check.exact_or_normalized
        )
        # A finding is verified only when every one of its citations is a
        # verbatim (exact or normalized) match in an existing filing, and there
        # are at least two of them.  An anchor-only quote is locatable but not
        # verbatim, so it never certifies a finding by itself.
        verified = (
            len(checks) >= 2
            and exact_or_normalized == len(checks)
            and all(check.filing_exists for check in checks)
        )

        earliest = valid_checks[0] if valid_checks else None
        latest = valid_checks[-1] if valid_checks else None
        word_diff = None
        if earliest is not None and latest is not None and earliest is not latest:
            word_diff = word_diff_tokens(earliest.quote, latest.quote)

        finding_checks.append(
            FindingCheck(
                id=str(raw_finding.get("id", f"F{finding_index + 1:02d}")),
                category=str(raw_finding.get("category", "") or ""),
                severity=str(raw_finding.get("severity", "") or ""),
                title=str(raw_finding.get("title", "") or ""),
                topic=str(raw_finding.get("topic", "") or ""),
                explanation=str(raw_finding.get("explanation", "") or ""),
                factual_summary=str(raw_finding.get("factual_summary", "") or ""),
                evidence=checks,
                year_span=(max(years) - min(years)) if years else 0,
                filings_spanned=len({check.filing_id for check in valid_checks}),
                cross_form={"10-K", "DEF 14A"}.issubset(forms),
                verified=verified,
                match_counts=dict(match_counts),
                earliest_quote=earliest.quote if earliest else "",
                latest_quote=latest.quote if latest else "",
                start_year=min(years) if years else None,
                end_year=max(years) if years else None,
                word_diff=word_diff,
            )
        )

    total_evidence = sum(len(finding.evidence) for finding in finding_checks)
    match_counts_all = Counter(
        check.match_type
        for finding in finding_checks
        for check in finding.evidence
    )
    missing = match_counts_all.get("missing", 0)
    missing_filing = sum(
        1
        for finding in finding_checks
        for check in finding.evidence
        if not check.filing_exists
    )
    verified_findings = sum(1 for finding in finding_checks if finding.verified)
    years_covered = sorted(
        {
            *[year for year in manifest.years_covered if year],
            *[
                check.fiscal_year
                for finding in finding_checks
                for check in finding.evidence
                if check.fiscal_year
            ],
        }
    )
    categories = Counter(
        finding.category for finding in finding_checks if finding.category
    )
    severities = Counter(
        finding.severity for finding in finding_checks if finding.severity
    )
    max_year_span = max(
        (finding.year_span for finding in finding_checks), default=0
    )
    cross_form_findings = sum(
        1 for finding in finding_checks if finding.cross_form
    )
    cross_form_verified = sum(
        1 for finding in finding_checks if finding.cross_form and finding.verified
    )

    stats = {
        "findings_total": len(finding_checks),
        "findings_verified": verified_findings,
        "findings_unverified": len(finding_checks) - verified_findings,
        "verified_rate": round(
            verified_findings / len(finding_checks), 4
        )
        if finding_checks
        else 0.0,
        "evidence_total": total_evidence,
        "evidence_exact": match_counts_all.get("exact", 0),
        "evidence_normalized": match_counts_all.get("normalized", 0),
        "evidence_substring_anchor": match_counts_all.get("substring_anchor", 0),
        "evidence_missing": missing,
        "evidence_missing_filing": missing_filing,
        "evidence_missing_quote": missing - missing_filing,
        "quote_accuracy": round(1.0 - (missing / total_evidence), 4)
        if total_evidence
        else 1.0,
        "hallucinated_quote_rate": round(missing / total_evidence, 4)
        if total_evidence
        else 0.0,
        "max_year_span": max_year_span,
        "cross_form_findings": cross_form_findings,
        "cross_form_verified": cross_form_verified,
        "findings_with_3plus_filings": sum(
            1 for finding in finding_checks if finding.filings_spanned >= 3
        ),
        "categories": dict(sorted(categories.items())),
        "severities": dict(sorted(severities.items())),
        "years_covered": years_covered,
        "filings_count": len(manifest.filings),
        "total_tokens": manifest.total_tokens,
        "packed_tokens": manifest.packed_tokens,
        "truncated": manifest.truncated,
    }
    if meta:
        stats.update(meta)

    manifest_summary = {
        "company": manifest.company,
        "ticker": manifest.ticker,
        "cik": manifest.cik,
        "years_covered": list(manifest.years_covered),
        "total_tokens": manifest.total_tokens,
        "packed_tokens": manifest.packed_tokens,
        "truncated": manifest.truncated,
        "filings": [filing.to_dict() for filing in manifest.filings],
    }

    return VerificationReport(
        company=str(company_arc.get("company", manifest.company) or manifest.company),
        ticker=str(company_arc.get("ticker", manifest.ticker) or manifest.ticker),
        years_covered=years_covered,
        findings=finding_checks,
        stats=stats,
        manifest_summary=manifest_summary,
        meta=dict(meta or {}),
    )


__all__ = [
    "EvidenceCheck",
    "FindingCheck",
    "VerificationReport",
    "normalize_quote",
    "verify_findings",
    "word_diff_tokens",
]
