"""Prompt construction for the single-request multi-year disclosure audit.

The prompt is deliberately strict about three things:

1. **One request, no tools.**  The model sees the whole packed archive and is
   told not to call tools or read external files.
2. **Verbatim citations.**  Every evidence item must contain an exact quote of
   20-240 characters copied from a named filing.
3. **Neutral language.**  The output describes textual differences only.  It
   does not speculate about intent, motive, or wrongdoing.

The 64K RAG baseline uses the same instructions and the same output schema;
only the context block differs.
"""

from __future__ import annotations

import json
from typing import Any

from .edgar import FilingManifest

CATEGORIES: tuple[str, ...] = (
    "target_revision",
    "risk_language_change",
    "metric_definition_change",
    "filing_proxy_comparison",
)

SEVERITIES: tuple[str, ...] = ("high", "medium", "low")

STATUS_LABELS: tuple[str, ...] = (
    "First appears",
    "Reworded",
    "Removed",
    "Revised target",
    "Expanded",
    "Met",
    "Not met",
    "Proxy metric",
    "Added",
    "Narrowed",
)

_CATEGORY_GUIDE = """\
- target_revision: a quantified target, commitment, guidance figure, or
  delivery/production goal in an earlier filing compared with a later target,
  revision, or reported outcome.
- risk_language_change: risk-factor wording that is added, removed, reworded,
  expanded, or narrowed between filings.
- metric_definition_change: a non-GAAP, segment, or accounting metric whose
  definition, label, components, or reconciliation changes.
- filing_proxy_comparison: a difference between the 10-K annual report and the
  DEF 14A proxy statement, especially executive incentive metrics, bonus
  statements, or pay-for-performance descriptions.
"""

_SCHEMA_EXAMPLE = {
    "company_arc": {
        "company": "Example Company",
        "ticker": "EXM",
        "years_covered": [2019, 2020, 2021, 2022, 2023, 2024],
        "executive_summary": (
            "Two to four neutral sentences summarizing the main textual "
            "differences across the archive."
        ),
    },
    "findings": [
        {
            "id": "F01",
            "category": "target_revision",
            "severity": "high",
            "title": "Delivery target revised",
            "topic": "aircraft delivery target",
            "explanation": (
                "Two to four neutral sentences describing what the earlier "
                "filing said and what the later filing says."
            ),
            "evidence": [
                {
                    "filing_id": "EXM-10K-2020",
                    "form": "10-K",
                    "fiscal_year": 2019,
                    "section": "Item 7 MD&A",
                    "para_id": "P0042",
                    "quote": (
                        "A contiguous verbatim quote of 20-240 characters "
                        "copied from this filing."
                    ),
                    "status_label": "First appears",
                },
                {
                    "filing_id": "EXM-10K-2021",
                    "form": "10-K",
                    "fiscal_year": 2020,
                    "section": "Item 7 MD&A",
                    "para_id": "P0051",
                    "quote": (
                        "A contiguous verbatim quote of 20-240 characters "
                        "copied from this filing."
                    ),
                    "status_label": "Not met",
                },
            ],
            "factual_summary": (
                "One or two neutral sentences stating the factual difference."
            ),
        }
    ],
}


def filing_inventory(manifest: FilingManifest) -> str:
    """Render the compact filing inventory included in the prompt."""

    lines: list[str] = []
    for filing in sorted(
        manifest.filings,
        key=lambda f: (f.filing_date or "", f.form, f.filing_id),
    ):
        lines.append(
            f"- filing_id={filing.filing_id} | form={filing.form} | "
            f"filed={filing.filing_date} | fiscal_year={filing.fiscal_year} | "
            f"accession={filing.accession} | url={filing.url}"
        )
    return "\n".join(lines)


def build_audit_prompt(
    manifest: FilingManifest,
    context_text: str,
    *,
    min_findings: int = 8,
    max_findings: int = 10,
) -> str:
    """Build the complete single-request audit prompt (corpus first, instructions last).

    ``context_text`` is either the full packed archive or the 64K retrieved
    context.  The instructions, schema and verifier contract are identical in
    both cases.
    """

    inventory = filing_inventory(manifest)
    years = ", ".join(str(year) for year in manifest.years_covered) or "unknown"
    schema_text = json.dumps(_SCHEMA_EXAMPLE, indent=2, ensure_ascii=False)

    return f"""\
FILING INVENTORY
{inventory}

FULL ARCHIVE
{context_text}

=== END OF ARCHIVE ===

You are a meticulous disclosure-difference analyst who just read the multi-year
archive of SEC filings above in chronological order. Each filing is wrapped in
a <filing ...> element and every paragraph begins with a stable identifier such
as [P0042].

TASK
Identify {min_findings}-{max_findings} concise, material, factual differences in
how the company describes its business, risks, targets, accounting metrics, legal
matters, contingencies, and executive compensation across the years covered
({years}). Keep explanations concise (1-2 sentences). Focus on four families:

{_CATEGORY_GUIDE}

STRICT NEUTRALITY RULE
Describe only what the filings say and how the text differs. Use factual verbs
such as "removed", "reworded", "first appears", "revised", "added", "expanded",
"narrowed", "met", and "not met". Do not speculate about intent, motive,
character, or consequences. Do not use sensational, accusatory, or loaded
language, and do not characterize any difference as improper or wrongful. This
is a factual text comparison, not an allegation or an endorsement.

ANTI-HALLUCINATION RULE
- Do NOT call any tools or read external files. Use only the archive above.
- Every finding MUST cite at least 2 evidence items from different fiscal years,
  or one 10-K and one DEF 14A. A finding with a single filing is invalid.
- Every evidence item MUST include the exact filing_id from the inventory and
  an exact verbatim quote copied from that filing's text. The quote must be
  25-180 characters, contiguous, and copied exactly. Do not use ellipses, do
  not paraphrase, and do not join separate paragraphs or table cells.
- Do not include the [Pxxxx] prefix, the filing wrapper, or any added labels
  inside the quote.
- For a removal, cite the earlier filing where the clause appeared verbatim AND
  the later filing section where it no longer appears, using a verbatim anchor
  quote from that later section (for example its heading or a nearby sentence).
  Use status_label "Removed" for the later item.
- If you cannot find a verbatim quote for an evidence item, omit that evidence
  item and the finding. Never invent a quote, filing id, year, or section.
- Use only filing_id values listed in the FILING INVENTORY. Never cite a filing
  that is not in the inventory.

OUTPUT CONTRACT
Return ONLY strict JSON. No markdown fence, no preamble, no commentary. The JSON
must match this schema exactly:

{schema_text}

Field rules:
- company_arc.company: the company name.
- company_arc.ticker: the ticker symbol.
- company_arc.years_covered: a sorted list of integer fiscal years.
- company_arc.executive_summary: 2-3 neutral sentences.
- findings: a list of {min_findings}-{max_findings} objects.
- finding.id: "F01", "F02", ... in order.
- finding.category: one of {list(CATEGORIES)}.
- finding.severity: one of {list(SEVERITIES)}.
- finding.title: a short neutral label (3-10 words).
- finding.topic: a short noun phrase naming the subject.
- finding.explanation: 1-2 neutral sentences.
- finding.evidence: 2-4 items. Each item must have filing_id, form,
  fiscal_year, section, para_id, quote, and status_label.
- finding.factual_summary: 1 concise neutral sentence.
- status_label: a neutral 1-3 word pill such as "First appears", "Reworded",
  "Removed", "Revised target", "Expanded", "Met", "Not met", or "Proxy metric".
  Use the same label for the same kind of change across findings.
- form: exactly "10-K" or "DEF 14A".
- fiscal_year: the integer fiscal year stated in the filing inventory.
- section: the section name where the quote appears, such as
  "Item 1A Risk Factors", "Item 7 MD&A", "Item 3 Legal Proceedings",
  "Note 12 Contingencies", or "Compensation Discussion and Analysis".
- para_id: the paragraph id without brackets, such as "P0042".
"""


def build_baseline_prompt(
    manifest: FilingManifest,
    retrieved_context: str,
    *,
    min_findings: int = 8,
    max_findings: int = 10,
) -> str:
    """The 64K RAG baseline uses the same instructions and schema."""

    return build_audit_prompt(
        manifest,
        retrieved_context,
        min_findings=min_findings,
        max_findings=max_findings,
    )


def prompt_metadata(manifest: FilingManifest, prompt: str) -> dict[str, Any]:
    """Small, serializable descriptor stored next to an audit run."""

    return {
        "ticker": manifest.ticker,
        "company": manifest.company,
        "filings": len(manifest.filings),
        "years_covered": list(manifest.years_covered),
        "prompt_chars": len(prompt),
        "categories": list(CATEGORIES),
        "severities": list(SEVERITIES),
        "status_labels": list(STATUS_LABELS),
    }


__all__ = [
    "CATEGORIES",
    "SEVERITIES",
    "STATUS_LABELS",
    "build_audit_prompt",
    "build_baseline_prompt",
    "filing_inventory",
    "prompt_metadata",
]
