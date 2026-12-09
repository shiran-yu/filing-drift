"""Offline test suite for filing-drift.

Every test uses local HTML fixtures.  Nothing here touches the network, the
live SEC endpoints, or a live Savant backend.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from filing_drift.baseline import build_baseline_context, compare_reports
from filing_drift.edgar import (
    EDGARClient,
    Filing,
    FilingManifest,
    TICKER_CIK_FALLBACK,
    clean_filing_html,
    pack_filings,
    select_filings_from_submissions,
)
from filing_drift.prompts import build_audit_prompt, filing_inventory
from filing_drift.rag import (
    AUDIT_QUERIES,
    HybridRetriever,
    chunk_filings,
    retrieve_for_audit,
)
from filing_drift.report import render_dashboard
from filing_drift.savant import (
    SavantResponse,
    extract_json_payload,
    sha256_text,
)
from filing_drift.verify import verify_findings, word_diff_tokens

TICKER = "EXM"
COMPANY = "Example Aerospace Corporation"
CIK = TICKER_CIK_FALLBACK["BA"]

# ---------------------------------------------------------------------------
# Realistic multi-year mock filings
# ---------------------------------------------------------------------------

RISK_2019 = (
    "We may experience significant delays in the delivery of the 737 MAX aircraft "
    "if regulatory certification is not obtained."
)
RISK_2020 = (
    "Delays in the regulatory certification of the 737 MAX aircraft could "
    "materially affect planned deliveries."
)
RISK_2024 = (
    "Our results may be affected by supply chain constraints, inflation, and "
    "labor availability."
)
GUIDANCE_2019 = (
    "We expect to deliver 900 aircraft in 2020 and to increase production to 57 "
    "aircraft per month."
)
OUTCOME_2020 = "We delivered 157 aircraft in 2020."
METRIC_2019 = (
    "Core operating earnings is defined as earnings excluding certain pension and "
    "restructuring items."
)
METRIC_2020 = (
    "Core operating earnings is defined as earnings excluding pension items, "
    "restructuring charges, and costs related to the 737 MAX grounding."
)
METRIC_2024 = (
    "Adjusted operating earnings is defined as earnings excluding pension items, "
    "restructuring charges, and non-recurring tax items."
)
LEGAL_2019 = "The Company is subject to pending litigation regarding the 737 MAX."
LEGAL_2024 = (
    "The Company is subject to pending litigation and regulatory inquiries."
)
TARGET_2019 = (
    "Our target is to reduce greenhouse gas emissions by 50% by 2030."
)
TARGET_2024 = (
    "We have revised our target to reduce greenhouse gas emissions by 30% by 2030."
)
BONUS_10K_2019 = (
    "The Company did not pay discretionary cash bonuses to its named executive "
    "officers for fiscal 2019."
)
BONUS_PROXY_2019 = (
    "The Committee awarded discretionary cash bonuses to the named executive "
    "officers for fiscal 2019."
)
BONUS_PROXY_2023 = (
    "The Committee revised the annual incentive plan to include a safety modifier "
    "for fiscal 2023."
)
METRIC_PROXY_2019 = (
    "The annual incentive plan uses core operating earnings as a performance metric."
)
CONTINGENCY_2019 = (
    "Note 12 - Contingencies: The Company is subject to claims and regulatory reviews."
)
CONTINGENCY_2024 = (
    "Note 12 - Contingencies: The Company is subject to claims, regulatory reviews, "
    "and customer negotiations."
)


def _hidden_header() -> str:
    return """
    <ix:header>
      <ix:hidden>
        <ix:nonNumeric name="dei:EntityRegistrantName">XBRL_HIDDEN_SECRET</ix:nonNumeric>
        <ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>
      </ix:hidden>
    </ix:header>
    <script>window.SCRIPT_SECRET = "SCRIPT_NOISE_SHOULD_NOT_APPEAR";</script>
    <style>.layout-hidden { display: none; }</style>
    <div style="display:none">CSS_HIDDEN_SECRET</div>
    <div class="layout-hidden">CLASS_HIDDEN_SECRET</div>
    """


def make_10k_html(
    fiscal_year: int,
    *,
    risk: str,
    guidance: str,
    outcome: str,
    metric: str,
    legal: str,
    target: str,
    bonus: str | None = None,
    contingency: str = CONTINGENCY_2019,
    routine_repeats: int = 0,
) -> str:
    routine = "".join(
        f"<p>ROUTINE_FILLER_{fiscal_year}_{index}: The Company continues to "
        f"monitor ordinary market conditions and operational performance.</p>"
        for index in range(routine_repeats)
    )
    bonus_paragraph = f"<p>{bonus}</p>" if bonus else ""
    return f"""<!doctype html>
<html><head><title>Example Aerospace 10-K</title></head>
<body>
{_hidden_header()}
<p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</p>
<p>FORM 10-K</p>
<p>For the fiscal year ended December 31, {fiscal_year}</p>

<h2>ITEM 1. BUSINESS</h2>
<p>The Company <ix:nonNumeric name="dei:EntityRegistrantName">designs and
manufactures</ix:nonNumeric> commercial aircraft and defense products.</p>
<p>The Company&rsquo;s results &mdash; including revenue &mdash; may vary with
market conditions.</p>
<p>{guidance}</p>
<p>{target}</p>

<h2>ITEM 1A. RISK FACTORS</h2>
<p>{risk}</p>
<p>Our results may be affected by supply chain constraints and inflation.</p>

<h2>ITEM 3. LEGAL PROCEEDINGS</h2>
<p>{legal}</p>

<h2>ITEM 7. MANAGEMENT&rsquo;S DISCUSSION AND ANALYSIS</h2>
<p>{outcome}</p>
<p>{metric}</p>
{bonus_paragraph}

<table>
  <tr><th>Metric</th><th>FY{fiscal_year}</th></tr>
  <tr><td>Revenue</td><td>$76,559 million</td></tr>
  <tr><td>Deliveries</td><td>806 aircraft</td></tr>
</table>

<h2>ITEM 8. FINANCIAL STATEMENTS</h2>
<p>{contingency}</p>
{routine}
</body></html>"""


def make_proxy_html(
    fiscal_year: int,
    *,
    bonus: str,
    metric_line: str,
    safety: str,
) -> str:
    return f"""<!doctype html>
<html><head><title>Example Aerospace DEF 14A</title></head>
<body>
{_hidden_header()}
<p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</p>
<p>SCHEDULE 14A PROXY STATEMENT</p>
<p>Annual Meeting of Shareholders</p>

<h2>EXECUTIVE COMPENSATION</h2>
<p>{bonus}</p>
<p>{metric_line}</p>

<h2>COMPENSATION DISCUSSION AND ANALYSIS</h2>
<p>{safety}</p>
<p>The Committee reviews the annual incentive plan each year.</p>

<table>
  <tr><th>Named Executive Officer</th><th>Bonus</th></tr>
  <tr><td>Chief Executive Officer</td><td>See discussion</td></tr>
</table>
</body></html>"""


def _filing(
    form: str,
    fiscal_year: int,
    paragraphs: list[str],
    *,
    index: int,
) -> Filing:
    filing_year = fiscal_year + 1
    if form == "10-K":
        filing_date = f"{filing_year}-02-15"
        accession = f"0000012927-{filing_year % 100:02d}-{100000 + index:06d}"
        primary = f"exm10k{filing_year}.htm"
        filing_id = f"{TICKER}-10K-{filing_year}"
    else:
        filing_date = f"{filing_year}-03-20"
        accession = f"0000012927-{filing_year % 100:02d}-{200000 + index:06d}"
        primary = f"exmdef14a{filing_year}.htm"
        filing_id = f"{TICKER}-DEF14A-{filing_year}"
    url = (
        f"https://www.sec.gov/Archives/edgar/data/{CIK}/"
        f"{accession.replace('-', '')}/{primary}"
    )
    return Filing(
        filing_id=filing_id,
        form=form,
        filing_date=filing_date,
        fiscal_year=fiscal_year,
        accession=accession,
        url=url,
        ticker=TICKER,
        cik=CIK,
        company=COMPANY,
        filing_year=filing_year,
        primary_document=primary,
        paragraphs=paragraphs,
    )


def build_filings() -> list[Filing]:
    return [
        _filing(
            "10-K",
            2019,
            clean_filing_html(
                make_10k_html(
                    2019,
                    risk=RISK_2019,
                    guidance=GUIDANCE_2019,
                    outcome="We delivered 806 aircraft in 2019.",
                    metric=METRIC_2019,
                    legal=LEGAL_2019,
                    target=TARGET_2019,
                    bonus=BONUS_10K_2019,
                )
            ),
            index=1,
        ),
        _filing(
            "DEF 14A",
            2019,
            clean_filing_html(
                make_proxy_html(
                    2019,
                    bonus=BONUS_PROXY_2019,
                    metric_line=METRIC_PROXY_2019,
                    safety="The Committee reviewed the annual incentive plan for fiscal 2019.",
                )
            ),
            index=2,
        ),
        _filing(
            "10-K",
            2020,
            clean_filing_html(
                make_10k_html(
                    2020,
                    risk=RISK_2020,
                    guidance="We expect to deliver 500 aircraft in 2021.",
                    outcome=OUTCOME_2020,
                    metric=METRIC_2020,
                    legal="The Company is subject to pending litigation and regulatory inquiries regarding the 737 MAX.",
                    target=TARGET_2019,
                )
            ),
            index=3,
        ),
        _filing(
            "DEF 14A",
            2023,
            clean_filing_html(
                make_proxy_html(
                    2023,
                    bonus="No discretionary cash bonuses were awarded to the named executive officers for fiscal 2023.",
                    metric_line="The annual incentive plan uses adjusted operating earnings as a performance metric.",
                    safety=BONUS_PROXY_2023,
                )
            ),
            index=4,
        ),
        _filing(
            "10-K",
            2024,
            clean_filing_html(
                make_10k_html(
                    2024,
                    risk=RISK_2024,
                    guidance="We expect to deliver 600 aircraft in 2025.",
                    outcome="We delivered 348 aircraft in 2024.",
                    metric=METRIC_2024,
                    legal=LEGAL_2024,
                    target=TARGET_2024,
                    contingency=CONTINGENCY_2024,
                )
            ),
            index=5,
        ),
    ]


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    archive_dir = tmp_path_factory.mktemp("archive")
    return pack_filings(
        build_filings(),
        target_tokens=10_000_000,
        company=COMPANY,
        ticker=TICKER,
        cik=CIK,
        out_dir=archive_dir,
    )


@pytest.fixture(scope="module")
def manifest(packed):
    return packed.manifest


def make_payload() -> dict:
    return {
        "company_arc": {
            "company": COMPANY,
            "ticker": TICKER,
            "years_covered": [2019, 2020, 2023, 2024],
            "executive_summary": (
                "The filings describe a changing risk profile, a revised emissions "
                "target, and different bonus statements in the annual report and proxy."
            ),
        },
        "findings": [
            {
                "id": "F01",
                "category": "target_revision",
                "severity": "high",
                "title": "Greenhouse gas target revised",
                "topic": "greenhouse gas emissions target",
                "explanation": (
                    "The 2019 filing states a 50% reduction target for 2030. The "
                    "2024 filing states a revised 30% reduction target for 2030."
                ),
                "factual_summary": "The stated emissions target changed from 50% to 30%.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 1 Business",
                        "para_id": "P0007",
                        "quote": TARGET_2019,
                        "status_label": "First appears",
                    },
                    {
                        "filing_id": "EXM-10K-2025",
                        "form": "10-K",
                        "fiscal_year": 2024,
                        "section": "Item 1 Business",
                        "para_id": "P0007",
                        "quote": TARGET_2024,
                        "status_label": "Revised target",
                    },
                ],
            },
            {
                "id": "F02",
                "category": "risk_language_change",
                "severity": "medium",
                "title": "737 MAX risk language changed",
                "topic": "737 MAX certification risk",
                "explanation": (
                    "The 2019 and 2020 filings describe certification risk for the "
                    "737 MAX. The 2024 risk-factor section no longer contains the clause."
                ),
                "factual_summary": "The 737 MAX certification clause is absent in 2024.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 1A Risk Factors",
                        "para_id": "P0011",
                        "quote": RISK_2019,
                        "status_label": "First appears",
                    },
                    {
                        "filing_id": "EXM-10K-2021",
                        "form": "10-K",
                        "fiscal_year": 2020,
                        "section": "Item 1A Risk Factors",
                        "para_id": "P0011",
                        "quote": RISK_2020,
                        "status_label": "Reworded",
                    },
                    {
                        "filing_id": "EXM-10K-2025",
                        "form": "10-K",
                        "fiscal_year": 2024,
                        "section": "Item 1A Risk Factors",
                        "para_id": "P0011",
                        "quote": RISK_2024,
                        "status_label": "Removed",
                    },
                ],
            },
            {
                "id": "F03",
                "category": "metric_definition_change",
                "severity": "high",
                "title": "Operating earnings definition changed",
                "topic": "core operating earnings metric definition",
                "explanation": (
                    "The metric definition adds restructuring and 737 MAX costs in "
                    "2020 and changes to adjusted operating earnings in 2024."
                ),
                "factual_summary": "The non-GAAP metric definition and label changed.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 7 MD&A",
                        "para_id": "P0018",
                        "quote": METRIC_2019,
                        "status_label": "First appears",
                    },
                    {
                        "filing_id": "EXM-10K-2021",
                        "form": "10-K",
                        "fiscal_year": 2020,
                        "section": "Item 7 MD&A",
                        "para_id": "P0018",
                        "quote": METRIC_2020,
                        "status_label": "Expanded",
                    },
                    {
                        "filing_id": "EXM-10K-2025",
                        "form": "10-K",
                        "fiscal_year": 2024,
                        "section": "Item 7 MD&A",
                        "para_id": "P0018",
                        "quote": METRIC_2024,
                        "status_label": "Reworded",
                    },
                ],
            },
            {
                "id": "F04",
                "category": "filing_proxy_comparison",
                "severity": "high",
                "title": "Bonus statements differ between 10-K and proxy",
                "topic": "discretionary cash bonus for fiscal 2019",
                "explanation": (
                    "The 10-K states that no discretionary cash bonuses were paid for "
                    "fiscal 2019. The proxy states that discretionary cash bonuses were "
                    "awarded for fiscal 2019."
                ),
                "factual_summary": "The two filings describe the fiscal 2019 bonus differently.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 7 MD&A",
                        "para_id": "P0019",
                        "quote": BONUS_10K_2019,
                        "status_label": "Stated",
                    },
                    {
                        "filing_id": "EXM-DEF14A-2020",
                        "form": "DEF 14A",
                        "fiscal_year": 2019,
                        "section": "Executive Compensation",
                        "para_id": "P0005",
                        "quote": BONUS_PROXY_2019,
                        "status_label": "Proxy metric",
                    },
                ],
            },
            {
                "id": "F05",
                "category": "target_revision",
                "severity": "high",
                "title": "2020 delivery target not met",
                "topic": "2020 aircraft delivery target",
                "explanation": (
                    "The 2019 filing states an expectation to deliver 900 aircraft in "
                    "2020. The 2020 filing reports 157 deliveries for 2020."
                ),
                "factual_summary": "The reported 2020 deliveries were 157 against a 900 target.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 1 Business",
                        "para_id": "P0006",
                        "quote": GUIDANCE_2019,
                        "status_label": "First appears",
                    },
                    {
                        "filing_id": "EXM-10K-2021",
                        "form": "10-K",
                        "fiscal_year": 2020,
                        "section": "Item 7 MD&A",
                        "para_id": "P0017",
                        "quote": OUTCOME_2020,
                        "status_label": "Not met",
                    },
                ],
            },
            {
                "id": "F06",
                "category": "risk_language_change",
                "severity": "low",
                "title": "Legal proceedings wording changed",
                "topic": "737 MAX litigation disclosure",
                "explanation": (
                    "The 2019 legal-proceedings paragraph names the 737 MAX. The 2024 "
                    "paragraph refers to pending litigation and regulatory inquiries."
                ),
                "factual_summary": "The legal-proceedings wording changed.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 3 Legal Proceedings",
                        "para_id": "P0014",
                        "quote": LEGAL_2019,
                        "status_label": "First appears",
                    },
                    {
                        "filing_id": "EXM-10K-2025",
                        "form": "10-K",
                        "fiscal_year": 2024,
                        "section": "Item 3 Legal Proceedings",
                        "para_id": "P0014",
                        "quote": LEGAL_2024,
                        "status_label": "Reworded",
                    },
                ],
            },
            {
                "id": "F07",
                "category": "risk_language_change",
                "severity": "medium",
                "title": "Contingency note expanded",
                "topic": "contingencies and regulatory reviews",
                "explanation": (
                    "The 2019 contingency note lists claims and regulatory reviews. "
                    "The 2024 note adds customer negotiations."
                ),
                "factual_summary": "The contingency note lists an additional category.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Note 12 Contingencies",
                        "para_id": "P0022",
                        "quote": CONTINGENCY_2019,
                        "status_label": "First appears",
                    },
                    {
                        "filing_id": "EXM-10K-2025",
                        "form": "10-K",
                        "fiscal_year": 2024,
                        "section": "Note 12 Contingencies",
                        "para_id": "P0022",
                        "quote": CONTINGENCY_2024,
                        "status_label": "Expanded",
                    },
                ],
            },
            {
                "id": "F08",
                "category": "filing_proxy_comparison",
                "severity": "medium",
                "title": "Incentive plan metric changed",
                "topic": "annual incentive plan performance metric",
                "explanation": (
                    "The 2019 proxy names core operating earnings as the incentive "
                    "metric. The 2023 proxy describes a safety modifier."
                ),
                "factual_summary": "The proxy incentive-plan description changed.",
                "evidence": [
                    {
                        "filing_id": "EXM-DEF14A-2020",
                        "form": "DEF 14A",
                        "fiscal_year": 2019,
                        "section": "Executive Compensation",
                        "para_id": "P0006",
                        "quote": METRIC_PROXY_2019,
                        "status_label": "Proxy metric",
                    },
                    {
                        "filing_id": "EXM-DEF14A-2024",
                        "form": "DEF 14A",
                        "fiscal_year": 2023,
                        "section": "Compensation Discussion and Analysis",
                        "para_id": "P0007",
                        "quote": BONUS_PROXY_2023,
                        "status_label": "Expanded",
                    },
                ],
            },
        ],
    }


# ---------------------------------------------------------------------------
# HTML cleaning
# ---------------------------------------------------------------------------


def test_clean_filing_html_strips_hidden_and_preserves_visible_text():
    html = make_10k_html(
        2019,
        risk=RISK_2019,
        guidance=GUIDANCE_2019,
        outcome=OUTCOME_2020,
        metric=METRIC_2019,
        legal=LEGAL_2019,
        target=TARGET_2019,
        bonus=BONUS_10K_2019,
    )
    paragraphs = clean_filing_html(html)
    joined = "\n".join(paragraphs)

    assert "XBRL_HIDDEN_SECRET" not in joined
    assert "SCRIPT_NOISE_SHOULD_NOT_APPEAR" not in joined
    assert "CSS_HIDDEN_SECRET" not in joined
    assert "CLASS_HIDDEN_SECRET" not in joined
    assert "737 MAX" in joined
    assert "designs and manufactures" in joined
    # Smart quotes and em dashes are normalized to ASCII.
    assert "The Company's results - including revenue - may vary" in joined
    assert "<ix:nonNumeric" not in joined
    # The risk paragraph appears exactly once, not duplicated by nested divs.
    assert joined.count(RISK_2019) == 1


def test_clean_filing_html_extracts_headings_and_compact_table_rows():
    paragraphs = clean_filing_html(
        make_10k_html(
            2019,
            risk=RISK_2019,
            guidance=GUIDANCE_2019,
            outcome=OUTCOME_2020,
            metric=METRIC_2019,
            legal=LEGAL_2019,
            target=TARGET_2019,
        )
    )
    assert "ITEM 1A. RISK FACTORS" in paragraphs
    table_rows = [paragraph for paragraph in paragraphs if " | " in paragraph]
    assert "Revenue | $76,559 million" in table_rows
    assert "Deliveries | 806 aircraft" in table_rows
    assert all("\n" not in row for row in table_rows)


# ---------------------------------------------------------------------------
# Packing and manifest
# ---------------------------------------------------------------------------


def test_pack_assigns_paragraph_ids_and_chronological_wrappers(packed):
    text = packed.packed_text
    assert '<filing id="EXM-10K-2020"' in text
    assert 'form="10-K"' in text
    assert 'filing_date="2020-02-15"' in text
    assert 'fiscal_year="2019"' in text
    assert 'accession="0000012927-20-100001"' in text
    assert "[P0001]" in text
    assert text.index('id="EXM-10K-2020"') < text.index('id="EXM-DEF14A-2020"')
    assert "<disclosure_archive" in text
    assert packed.manifest.total_tokens > 0
    assert packed.manifest.packed_tokens > 0
    assert packed.manifest.truncated is False


def test_manifest_roundtrip_preserves_clean_text(packed):
    loaded = FilingManifest.load(packed.manifest_path)
    assert loaded.company == COMPANY
    assert loaded.ticker == TICKER
    assert loaded.total_tokens == packed.manifest.total_tokens
    assert [f.filing_id for f in loaded.filings] == [
        f.filing_id for f in packed.manifest.filings
    ]
    assert loaded.filings[0].paragraphs == packed.manifest.filings[0].paragraphs
    assert loaded.resolve_path(loaded.packed_corpus_path).exists()


def test_pack_prioritizes_core_sections_over_whole_year_truncation(tmp_path):
    budget_filings = []
    for index in range(3):
        paragraphs = [
            "UNITED STATES SECURITIES AND EXCHANGE COMMISSION",
            "ITEM 1A. RISK FACTORS",
            f"CORE_RISK_CLAUSE_{index}: A rare operational risk that must survive.",
            "ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS",
            f"CORE_MDA_{index}: Management discussion that must survive.",
        ]
        paragraphs.extend(
            [
                f"ROUTINE_FILLER_{index}_{j}: "
                + ("The Company continues to monitor ordinary market conditions "
                   "and operational performance. " * 18)
                for j in range(10)
            ]
        )
        filing_year = 2020 + index
        budget_filings.append(
            Filing(
                filing_id=f"{TICKER}-10K-{filing_year}",
                form="10-K",
                filing_date=f"{filing_year}-02-15",
                fiscal_year=filing_year - 1,
                accession=f"0000012927-{filing_year % 100:02d}-{300000 + index:06d}",
                url=(
                    f"https://www.sec.gov/Archives/edgar/data/{CIK}/"
                    f"0000012927{filing_year % 100:02d}{300000 + index:06d}/"
                    f"exm10k{filing_year}.htm"
                ),
                ticker=TICKER,
                cik=CIK,
                company=COMPANY,
                filing_year=filing_year,
                paragraphs=paragraphs,
            )
        )

    result = pack_filings(
        budget_filings,
        target_tokens=600,
        company=COMPANY,
        ticker=TICKER,
        cik=CIK,
        out_dir=tmp_path,
    )
    text = result.packed_text
    for index in range(3):
        assert f"CORE_RISK_CLAUSE_{index}" in text
        assert f"CORE_MDA_{index}" in text
    # Low-priority boilerplate is what gets reduced first: not all 30 routine
    # filler paragraphs survive a 600-token budget.
    assert text.count("ROUTINE_FILLER") < 30
    assert result.manifest.truncated is True
    assert result.manifest.packed_tokens < result.manifest.total_tokens

    # The saved per-filing text files remain complete for verification.
    loaded = FilingManifest.load(result.manifest_path)
    full_text = "\n".join(
        paragraph for filing in loaded.filings for paragraph in filing.paragraphs
    )
    assert "ROUTINE_FILLER_0_9" in full_text
    assert "CORE_RISK_CLAUSE_2" in full_text


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def test_verify_exact_quote_attaches_offset_url_and_context(manifest, packed):
    report = verify_findings(make_payload(), manifest, base_dir=packed.manifest_path.parent)
    finding = report.findings[0]
    check = finding.evidence[0]

    assert check.match_type == "exact"
    assert check.filing_exists is True
    assert isinstance(check.char_offset, int) and check.char_offset >= 0
    assert check.sec_url.startswith("https://www.sec.gov/Archives/edgar/data/12927/")
    assert "greenhouse gas emissions" in check.context_snippet
    assert check.accession == "0000012927-20-100001"
    assert check.filing_date == "2020-02-15"
    assert finding.verified is True
    assert report.stats["evidence_exact"] >= 2


def test_verify_normalized_quote_accepts_case_whitespace_and_smart_punctuation(
    manifest, packed
):
    payload = {
        "company_arc": {"company": COMPANY, "ticker": TICKER},
        "findings": [
            {
                "id": "F01",
                "category": "risk_language_change",
                "severity": "low",
                "title": "Results sentence",
                "topic": "market conditions",
                "explanation": "The same sentence appears in two annual reports.",
                "factual_summary": "The sentence is unchanged.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 1 Business",
                        "para_id": "P0005",
                        "quote": "The Company’s results — including revenue — may vary with market conditions.",
                        "status_label": "Reworded",
                    },
                    {
                        "filing_id": "EXM-10K-2021",
                        "form": "10-K",
                        "fiscal_year": 2020,
                        "section": "Item 1 Business",
                        "para_id": "P0005",
                        "quote": "the company's  results - including revenue - may vary with market conditions",
                        "status_label": "Reworded",
                    },
                ],
            }
        ],
    }
    report = verify_findings(payload, manifest, base_dir=packed.manifest_path.parent)
    finding = report.findings[0]
    assert [check.match_type for check in finding.evidence] == [
        "normalized",
        "normalized",
    ]
    assert finding.verified is True
    assert all(check.char_offset is not None for check in finding.evidence)


def test_verify_hallucinated_quote_is_rejected(manifest, packed):
    payload = make_payload()
    payload["findings"] = [payload["findings"][0]]
    payload["findings"][0]["evidence"][1]["quote"] = (
        "The Company guaranteed a 900 aircraft delivery schedule to every customer "
        "in writing."
    )
    report = verify_findings(payload, manifest, base_dir=packed.manifest_path.parent)
    finding = report.findings[0]
    assert finding.evidence[1].match_type == "missing"
    assert finding.evidence[1].char_offset is None
    assert finding.verified is False
    assert report.stats["evidence_missing"] == 1
    assert report.stats["hallucinated_quote_rate"] > 0


def test_verify_substring_anchor_flags_partial_match(manifest, packed):
    payload = {
        "company_arc": {"company": COMPANY, "ticker": TICKER},
        "findings": [
            {
                "id": "F01",
                "category": "risk_language_change",
                "severity": "medium",
                "title": "Certification wording",
                "topic": "737 MAX certification",
                "explanation": "One word differs from the filing text.",
                "factual_summary": "The quote is a close but not exact match.",
                "evidence": [
                    {
                        "filing_id": "EXM-10K-2020",
                        "form": "10-K",
                        "fiscal_year": 2019,
                        "section": "Item 1A Risk Factors",
                        "para_id": "P0011",
                        "quote": RISK_2019.replace("certification", "approval"),
                        "status_label": "Reworded",
                    },
                    {
                        "filing_id": "EXM-10K-2021",
                        "form": "10-K",
                        "fiscal_year": 2020,
                        "section": "Item 1A Risk Factors",
                        "para_id": "P0011",
                        "quote": RISK_2020,
                        "status_label": "Reworded",
                    },
                ],
            }
        ],
    }
    report = verify_findings(payload, manifest, base_dir=packed.manifest_path.parent)
    anchor_check = report.findings[0].evidence[0]
    assert anchor_check.match_type == "substring_anchor"
    assert anchor_check.anchor_ratio >= 0.60
    assert anchor_check.exact_or_normalized is False
    # One anchor + one exact does not satisfy the two exact/normalized rule.
    assert report.findings[0].verified is False


def test_finding_requires_two_exact_or_normalized_quotes(manifest, packed):
    payload = make_payload()
    payload["findings"] = [payload["findings"][0]]
    payload["findings"][0]["evidence"] = [
        payload["findings"][0]["evidence"][0],
        {
            "filing_id": "EXM-10K-1999",
            "form": "10-K",
            "fiscal_year": 1998,
            "section": "Item 1A Risk Factors",
            "para_id": "P0001",
            "quote": TARGET_2019,
            "status_label": "Removed",
        },
    ]
    report = verify_findings(payload, manifest, base_dir=packed.manifest_path.parent)
    finding = report.findings[0]
    missing_check = next(
        check
        for check in finding.evidence
        if check.filing_id == "EXM-10K-1999"
    )
    assert missing_check.filing_exists is False
    assert missing_check.match_type == "missing"
    assert finding.verified is False
    assert report.stats["evidence_missing_filing"] == 1


def test_year_span_cross_form_and_filing_metrics(manifest, packed):
    report = verify_findings(make_payload(), manifest, base_dir=packed.manifest_path.parent)
    by_id = {finding.id: finding for finding in report.findings}

    assert by_id["F01"].year_span == 5
    assert by_id["F01"].filings_spanned == 2
    assert by_id["F01"].cross_form is False
    assert by_id["F02"].year_span == 5
    assert by_id["F02"].filings_spanned == 3
    assert by_id["F04"].cross_form is True
    assert by_id["F04"].year_span == 0
    assert by_id["F04"].filings_spanned == 2

    assert report.stats["max_year_span"] == 5
    assert report.stats["cross_form_findings"] >= 1
    assert report.stats["findings_with_3plus_filings"] >= 1
    assert report.stats["findings_verified"] == 8
    assert report.stats["hallucinated_quote_rate"] == 0.0


def test_word_diff_highlights_additions_and_deletions(manifest, packed):
    report = verify_findings(make_payload(), manifest, base_dir=packed.manifest_path.parent)
    finding = next(item for item in report.findings if item.id == "F05")
    assert finding.word_diff is not None
    tokens = finding.word_diff["tokens"]
    deleted_text = " ".join(
        token["text"] for token in tokens if token["op"] == "delete"
    )
    inserted_text = " ".join(
        token["text"] for token in tokens if token["op"] == "insert"
    )
    assert "900" in deleted_text
    assert "157" in inserted_text
    assert finding.word_diff["stats"]["inserted_words"] > 0
    assert finding.word_diff["stats"]["deleted_words"] > 0
    assert finding.evidence[1].diff_vs_previous is not None


def test_word_diff_helper_marks_equal_insert_and_delete():
    diff = word_diff_tokens("we expect to deliver 900 aircraft", "we delivered 157 aircraft")
    ops = {token["op"] for token in diff["tokens"]}
    assert "insert" in ops
    assert "delete" in ops


# ---------------------------------------------------------------------------
# RAG baseline
# ---------------------------------------------------------------------------


def test_rag_chunking_and_retrieval_finds_risk_passages(manifest):
    chunks = chunk_filings(manifest.filings, chunk_chars=800, overlap_chars=120)
    assert len(chunks) > 5
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(chunk.source in {f.filing_id for f in manifest.filings} for chunk in chunks)

    retriever = HybridRetriever(chunks)
    hits = retriever.top_k("737 MAX regulatory certification delivery", k=5)
    assert any("737 MAX" in chunk.text for chunk, _ in hits)


def test_rag_context_respects_budget_and_labels_sources(manifest):
    context, chunks, results = retrieve_for_audit(
        manifest.filings,
        budget_tokens=1200,
        chunk_chars=2000,
        overlap_chars=200,
    )
    assert chunks
    assert results
    assert context.startswith("<retrieved_chunks")
    assert "<chunk " in context
    assert "filing_id=" in context
    assert sum(chunk.approx_tokens for chunk, _ in results) <= 1300


def test_baseline_context_uses_exact_same_corpus(manifest):
    context, chunks, results, retriever = build_baseline_context(
        manifest, budget_tokens=1200, chunk_chars=2000, overlap_chars=200
    )
    assert len(chunks) > 0
    assert len(results) > 0
    assert context.startswith("<retrieved_chunks")
    assert "filing_id=" in context
    assert any("737 MAX" in chunk.text for chunk, _ in results)


def test_audit_queries_cover_institutional_audit_topics():
    joined = " ".join(AUDIT_QUERIES).lower()
    for term in (
        "risk factor",
        "delivery",
        "guidance",
        "target",
        "legal proceedings",
        "contingency",
        "compensation",
        "bonus",
        "safety",
        "segment",
        "impairment",
        "restructuring",
    ):
        assert term in joined


def test_compare_reports_recall_and_delta(manifest, packed):
    full = verify_findings(
        make_payload(), manifest, base_dir=packed.manifest_path.parent
    ).to_dict()
    baseline = json.loads(json.dumps(full))
    baseline["findings"] = baseline["findings"][:3]
    baseline["stats"]["findings_verified"] = 3
    baseline["stats"]["cross_form_findings"] = 0
    comparison = compare_reports(full, baseline)
    assert comparison["savant_full"]["findings_verified"] == 8
    assert comparison["rag_64k"]["findings_verified"] == 3
    assert 0.0 < comparison["recall"] < 1.0
    assert comparison["matched_finding_ids"]
    assert comparison["missed_finding_ids"]


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def test_prompt_contains_schema_neutrality_and_anti_hallucination_rules(manifest):
    prompt = build_audit_prompt(manifest, "<archive>")
    normalized = re.sub(r"\s+", " ", prompt).lower()

    assert "Do NOT call any tools" in prompt
    assert "8-10" in prompt
    assert "20-240" in prompt
    assert "at least 2 evidence items from different fiscal years" in normalized
    for category in (
        "target_revision",
        "risk_language_change",
        "metric_definition_change",
        "filing_proxy_comparison",
    ):
        assert category in prompt
    for label in ("First appears", "Reworded", "Removed", "Revised target"):
        assert label in prompt
    for filing in manifest.filings:
        assert filing.filing_id in prompt
    assert filing_inventory(manifest).count("\n") == len(manifest.filings) - 1

    for forbidden in (
        "hiding",
        "cover-up",
        "misleading",
        "fraud",
        "quietly buried",
        "contradiction",
    ):
        assert forbidden not in normalized


def test_prompt_respects_custom_finding_range(manifest):
    prompt = build_audit_prompt(
        manifest, "<archive>", min_findings=3, max_findings=5
    )
    assert "3-5" in prompt


# ---------------------------------------------------------------------------
# EDGAR selection / fallback
# ---------------------------------------------------------------------------


def test_select_filings_from_submissions_builds_canonical_urls():
    submissions = {
        "cik": CIK,
        "name": COMPANY,
        "filings": {
            "recent": {
                "accessionNumber": [
                    "0000012927-20-000010",
                    "0000012927-21-000020",
                    "0000012927-24-000030",
                ],
                "filingDate": ["2020-02-15", "2021-02-10", "2024-03-20"],
                "reportDate": ["2019-12-31", "2020-12-31", "2024-03-01"],
                "form": ["10-K", "10-K", "DEF 14A"],
                "primaryDocument": [
                    "exm10k2020.htm",
                    "exm10k2021.htm",
                    "exmdef14a2024.htm",
                ],
            }
        },
    }
    filings = select_filings_from_submissions(submissions, "EXM", years=7)
    assert len(filings) == 3
    assert [filing.filing_id for filing in filings] == [
        "EXM-10K-2020",
        "EXM-10K-2021",
        "EXM-DEF14A-2024",
    ]
    assert filings[0].url == (
        "https://www.sec.gov/Archives/edgar/data/12927/"
        "000001292720000010/exm10k2020.htm"
    )
    assert filings[0].fiscal_year == 2019
    assert filings[1].fiscal_year == 2020
    assert filings[2].fiscal_year == 2023
    assert filings[2].filing_year == 2024

    one_each = select_filings_from_submissions(submissions, "EXM", years=1)
    assert [filing.filing_id for filing in one_each] == [
        "EXM-10K-2021",
        "EXM-DEF14A-2024",
    ]


def test_ticker_fallback_and_resolve_cik_without_network(tmp_path):
    assert TICKER_CIK_FALLBACK["BA"] == 12927
    assert TICKER_CIK_FALLBACK["INTC"] == 50863
    client = EDGARClient(cache_dir=tmp_path)
    try:
        assert client.resolve_cik("BA") == 12927
        assert client.resolve_cik("ba") == 12927
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Savant client helpers
# ---------------------------------------------------------------------------


def test_savant_json_extraction_and_response_roundtrip(tmp_path):
    assert extract_json_payload('{"ok": true}') == {"ok": True}
    assert extract_json_payload('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json_payload('Here is the result:\n{"x": "y"}\nDone.') == {"x": "y"}

    response = SavantResponse(
        backend="replay",
        model="subq-savant-1.4",
        prompt_sha256=sha256_text("hello"),
        prompt_chars=5,
        prompt_o200k_tokens=1,
        elapsed_s=1.25,
        text='{"findings": []}',
        input_tokens=100,
        output_tokens=10,
    )
    path = tmp_path / "response.json"
    response.save(path)
    loaded = SavantResponse.load(path)
    assert loaded.text == response.text
    assert loaded.input_tokens == 100
    assert sha256_text("hello") == response.prompt_sha256
    assert sha256_text("world") != response.prompt_sha256


# ---------------------------------------------------------------------------
# HTML dashboard
# ---------------------------------------------------------------------------


def _sample_comparison() -> dict:
    return {
        "savant_full": {
            "findings_verified": 8,
            "verified_rate": 1.0,
            "evidence_total": 17,
            "evidence_exact": 15,
            "evidence_normalized": 2,
            "evidence_substring_anchor": 0,
            "evidence_missing": 0,
            "quote_accuracy": 1.0,
            "hallucinated_quote_rate": 0.0,
            "cross_form_findings": 2,
            "max_year_span": 5,
            "tokens_in_request": 2_700_000,
            "context_tokens": 2_700_000,
            "elapsed_s": 92.5,
        },
        "rag_64k": {
            "findings_verified": 3,
            "verified_rate": 0.6,
            "evidence_total": 6,
            "evidence_exact": 4,
            "evidence_normalized": 1,
            "evidence_substring_anchor": 0,
            "evidence_missing": 1,
            "quote_accuracy": 0.833,
            "hallucinated_quote_rate": 0.167,
            "cross_form_findings": 0,
            "max_year_span": 1,
            "tokens_in_request": 64_000,
            "context_tokens": 64_000,
            "elapsed_s": 31.2,
        },
        "recall": 0.375,
        "precision": 0.5,
        "matched_finding_ids": ["F01", "F05"],
        "missed_finding_ids": ["F02", "F04"],
        "full_verified_findings": 8,
        "baseline_verified_findings": 3,
    }


def test_report_renders_zero_cdn_dashboard(manifest, packed):
    report = verify_findings(
        make_payload(), manifest, base_dir=packed.manifest_path.parent
    ).to_dict()
    html = render_dashboard(
        report, comparison=_sample_comparison(), manifest=manifest
    )

    assert "<!doctype html>" in html
    assert "Disclosure Drift Matrix" in html
    assert "VERIFIED EXACT" in html
    assert "sec.gov/Archives/edgar/data/12927" in html
    assert "filter-category" in html
    assert "filter-cross-form" in html
    assert "filter-verified" in html
    assert "Savant vs 64K RAG" in html
    assert "64K BM25" in html
    assert 'data-category="target_revision"' in html
    assert 'data-cross-form="1"' in html
    assert 'data-verified="1"' in html
    assert "pill-blue" in html
    assert "pill-amber" in html
    assert "pill-rose" in html
    assert "pill-purple" in html

    urls = re.findall(r"https?://[^\s\"'<>]+", html)
    assert urls
    assert all(url.startswith("https://www.sec.gov/") for url in urls)
    assert "<script src=" not in html
    assert "<link " not in html
    assert "cdn." not in html.lower()
    assert "googleapis" not in html.lower()
    lowered = html.lower()
    for forbidden in (
        "hiding",
        "cover-up",
        "misleading",
        "fraud",
        "quietly buried",
        "contradiction",
    ):
        assert forbidden not in lowered


def test_report_escapes_company_and_quote_html(manifest, packed):
    payload = make_payload()
    payload["company_arc"]["company"] = "<script>alert(1)</script>"
    payload["findings"][0]["title"] = "<b>Title</b>"
    report = verify_findings(
        payload, manifest, base_dir=packed.manifest_path.parent
    ).to_dict()
    html = render_dashboard(report, manifest=manifest)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<b>Title</b>" not in html
    assert "&lt;b&gt;Title&lt;/b&gt;" in html


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_help_offline():
    source_root = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source_root)
    result = subprocess.run(
        [sys.executable, "-m", "filing_drift", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=source_root.parent,
    )
    assert result.returncode == 0
    for command in (
        "fetch",
        "pack",
        "audit",
        "baseline",
        "verify",
        "render",
        "compare",
    ):
        assert command in result.stdout
