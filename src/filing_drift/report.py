"""Zero-CDN dark-theme Interactive Multi-Year Disclosure Drift Explorer.

The dashboard is a single self-contained HTML file.  There are no external
stylesheets, fonts, scripts, images, or analytics.  The only outbound links are
direct ``sec.gov`` archive URLs attached to verified quotes.

Tone is deliberately neutral: the page reports textual differences and lets the
reader inspect the underlying SEC excerpts.  It does not characterize intent,
motive, or wrongdoing, and it includes no company logos or endorsement.
"""

from __future__ import annotations

import html as html_lib
from pathlib import Path
from typing import Any, Iterable, Sequence

from .edgar import FilingManifest

CATEGORY_LABELS = {
    "target_revision": "Target revision",
    "risk_language_change": "Risk language",
    "metric_definition_change": "Metric definition",
    "filing_proxy_comparison": "10-K / proxy comparison",
}

SEVERITY_LABELS = {"high": "High", "medium": "Medium", "low": "Low"}

FORM_SHORT = {"10-K": "10-K", "DEF 14A": "PROXY"}


def _esc(value: Any) -> str:
    return html_lib.escape(str(value if value is not None else ""), quote=True)


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def _human_tokens(value: Any) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return "0"
    if number >= 1_000_000:
        return f"{number / 1_000_000:.2f}M"
    if number >= 1_000:
        return f"{number / 1_000:.1f}K"
    return str(number)


def _pct(value: Any, digits: int = 0) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "0%"


def _safe_sec_url(url: Any) -> str:
    text = str(url or "").strip()
    if text.startswith("https://www.sec.gov/") or text.startswith(
        "https://data.sec.gov/"
    ):
        return text
    return ""


def _as_report_dict(report: Any) -> dict[str, Any]:
    if hasattr(report, "to_dict"):
        return report.to_dict()
    return dict(report or {})


def _as_manifest_dict(manifest: Any) -> dict[str, Any]:
    if manifest is None:
        return {}
    if isinstance(manifest, FilingManifest):
        return manifest.to_dict()
    if hasattr(manifest, "to_dict"):
        return manifest.to_dict()
    return dict(manifest or {})


def _status_color(label: str) -> str:
    lowered = (label or "").lower()
    if "not met" in lowered:
        return "rose"
    if "first" in lowered or "appear" in lowered:
        return "blue"
    if "reword" in lowered or "revis" in lowered or "amend" in lowered:
        return "amber"
    if "remov" in lowered or "delet" in lowered or "absent" in lowered:
        return "rose"
    if "proxy" in lowered:
        return "purple"
    if "met" in lowered:
        return "green"
    if "expand" in lowered or "add" in lowered:
        return "teal"
    if "narrow" in lowered:
        return "amber"
    return "slate"


def _pill(label: str, extra_class: str = "", title: str = "") -> str:
    color = _status_color(label)
    title_attr = f' title="{_esc(title)}"' if title else ""
    return (
        f'<span class="pill pill-{color} {extra_class}"{title_attr}>'
        f"{_esc(label)}</span>"
    )


def _badge(match_type: str) -> str:
    labels = {
        "exact": ("VERIFIED EXACT", "badge-exact"),
        "normalized": ("VERIFIED NORMALIZED", "badge-normalized"),
        "substring_anchor": ("VERIFIED ANCHOR", "badge-anchor"),
        "missing": ("NOT VERIFIED", "badge-missing"),
    }
    label, css = labels.get(match_type, ("NOT VERIFIED", "badge-missing"))
    return f'<span class="badge {css}">{label}</span>'


def _diff_html(tokens: Sequence[dict[str, Any]] | None, fallback: str) -> str:
    if not tokens:
        return _esc(fallback)
    parts: list[str] = []
    for token in tokens:
        text = _esc(token.get("text", ""))
        op = token.get("op", "equal")
        if op == "insert":
            parts.append(f'<ins class="diff-ins">{text}</ins>')
        elif op == "delete":
            parts.append(f'<del class="diff-del">{text}</del>')
        else:
            parts.append(text)
    return " ".join(parts)


def _status_pills_for_year(
    finding: dict[str, Any],
    year: int,
    detail_id: str,
) -> str:
    matches = [
        evidence
        for evidence in finding.get("evidence", [])
        if int(evidence.get("fiscal_year", 0) or 0) == int(year)
    ]
    if not matches:
        return '<td class="matrix-empty" aria-label="no evidence">·</td>'
    pills: list[str] = []
    for evidence in matches:
        label = str(evidence.get("status_label", "") or "Evidence")
        form = FORM_SHORT.get(str(evidence.get("form", "")), str(evidence.get("form", "")))
        quote = str(evidence.get("quote", ""))
        pills.append(
            f'<span class="pill-wrap" data-toggle="{_esc(detail_id)}">'
            f'{_pill(label, extra_class="pill-with-form", title=quote)}'
            f'<span class="pill-form">{_esc(form)}</span></span>'
        )
    return f'<td class="matrix-cell">{"".join(pills)}</td>'


def _quote_card(evidence: dict[str, Any]) -> str:
    match_type = str(evidence.get("match_type", "missing"))
    quote = str(evidence.get("quote", ""))
    diff = evidence.get("diff_vs_previous")
    diff_tokens = diff.get("tokens") if isinstance(diff, dict) else None
    quote_html = _diff_html(diff_tokens, quote)
    sec_url = _safe_sec_url(evidence.get("sec_url"))
    accession = _esc(evidence.get("accession", ""))
    filing_id = _esc(evidence.get("filing_id", ""))
    filing_date = _esc(evidence.get("filing_date", ""))
    section = _esc(evidence.get("section", ""))
    form = _esc(evidence.get("form", ""))
    year = evidence.get("fiscal_year", "")
    para_id = _esc(evidence.get("para_id", ""))
    context = str(evidence.get("context_snippet", ""))
    offset = evidence.get("char_offset")

    link = (
        f'<a class="sec-link" href="{_esc(sec_url)}" target="_blank" '
        f'rel="noopener noreferrer">sec.gov ↗</a>'
        if sec_url
        else '<span class="sec-link muted">no archive URL</span>'
    )
    context_block = (
        f'<details class="context"><summary>SEC context · char '
        f'{_fmt_int(offset) if offset is not None else "—"}</summary>'
        f'<code>{_esc(context)}</code></details>'
        if context
        else ""
    )
    meta_bits = [
        f'<span class="meta-form">{form}</span>',
        f'<span>FY{_esc(year)}</span>',
    ]
    if section:
        meta_bits.append(f"<span>{section}</span>")
    if para_id:
        meta_bits.append(f"<span>{para_id}</span>")

    return f"""\
<article class="quote-card {'quote-missing' if match_type == 'missing' else ''}">
  <header class="quote-head">
    <div>
      <div class="quote-filing">{filing_id}</div>
      <div class="quote-meta">{' · '.join(meta_bits)}</div>
    </div>
    {_pill(str(evidence.get('status_label', '') or 'Evidence'))}
  </header>
  <blockquote class="quote-text">{quote_html}</blockquote>
  {context_block}
  <footer class="quote-foot">
    {_badge(match_type)}
    <span class="accession">accession {accession}</span>
    <span class="filed">filed {filing_date}</span>
    {link}
  </footer>
</article>\n"""


def _detail_row(finding: dict[str, Any], detail_id: str, colspan: int) -> str:
    evidence = sorted(
        finding.get("evidence", []),
        key=lambda item: (
            int(item.get("fiscal_year", 0) or 0),
            str(item.get("filing_date", "")),
            FORM_SHORT.get(str(item.get("form", "")), "Z"),
        ),
    )
    cards = "".join(_quote_card(item) for item in evidence)
    if not cards:
        cards = '<p class="muted">No evidence items were returned for this finding.</p>'
    category = CATEGORY_LABELS.get(
        str(finding.get("category", "")), str(finding.get("category", ""))
    )
    severity = SEVERITY_LABELS.get(
        str(finding.get("severity", "")), str(finding.get("severity", ""))
    )
    word_diff = finding.get("word_diff")
    diff_note = ""
    if isinstance(word_diff, dict):
        stats = word_diff.get("stats", {})
        diff_note = (
            f'<div class="diff-note">Earliest → latest wording: '
            f'<span class="diff-ins">+{_fmt_int(stats.get("inserted_words", 0))} added</span> '
            f'<span class="diff-del">−{_fmt_int(stats.get("deleted_words", 0))} removed</span> '
            f'· {_fmt_int(stats.get("equal_words", 0))} unchanged words</div>'
        )
    return f"""\
<tr class="detail-row" id="{_esc(detail_id)}" hidden>
  <td colspan="{colspan}">
    <div class="detail-shell">
      <div class="detail-head">
        <div>
          <div class="detail-eyebrow">{_esc(finding.get('id', ''))} · {_esc(category)} · {_esc(severity)}</div>
          <h3>{_esc(finding.get('title', 'Untitled finding'))}</h3>
          <div class="detail-topic">{_esc(finding.get('topic', ''))}</div>
        </div>
        <div class="detail-stats">
          <span>{_fmt_int(finding.get('filings_spanned', 0))} filings</span>
          <span>{_fmt_int(finding.get('year_span', 0))}y span</span>
          <span>{'10-K ↔ Proxy' if finding.get('cross_form') else 'Single form'}</span>
        </div>
      </div>
      <p class="detail-explanation">{_esc(finding.get('explanation', ''))}</p>
      <p class="detail-summary">{_esc(finding.get('factual_summary', ''))}</p>
      {diff_note}
      <div class="quote-grid">{cards}</div>
    </div>
  </td>
</tr>\n"""


def _finding_row(
    finding: dict[str, Any],
    index: int,
    years: Sequence[int],
) -> tuple[str, str, dict[str, Any]]:
    detail_id = f"detail-{index}"
    category = str(finding.get("category", ""))
    severity = str(finding.get("severity", ""))
    verified = bool(finding.get("verified"))
    cross_form = bool(finding.get("cross_form"))
    cells = "".join(
        _status_pills_for_year(finding, year, detail_id) for year in years
    )
    title = str(finding.get("title", "") or "Untitled finding")
    finding_id = str(finding.get("id", f"F{index + 1:02d}"))
    category_label = CATEGORY_LABELS.get(category, category)
    severity_label = SEVERITY_LABELS.get(severity, severity)
    verified_badge = (
        '<span class="mini-badge mini-ok">verified</span>'
        if verified
        else '<span class="mini-badge mini-warn">unverified</span>'
    )
    row = f"""\
<tr class="finding-row" id="row-{index}" data-detail="{_esc(detail_id)}"
    data-category="{_esc(category)}" data-severity="{_esc(severity)}"
    data-cross-form="{'1' if cross_form else '0'}"
    data-verified="{'1' if verified else '0'}">
  <td class="finding-cell">
    <button class="row-toggle" type="button" aria-expanded="false"
            data-toggle="{_esc(detail_id)}" aria-controls="{_esc(detail_id)}">
      <span class="chevron" aria-hidden="true">›</span>
    </button>
    <div class="finding-main">
      <div class="finding-line">
        <span class="finding-id">{_esc(finding_id)}</span>
        <span class="finding-title">{_esc(title)}</span>
      </div>
      <div class="finding-meta">
        <span class="cat-dot cat-{_esc(category)}"></span>
        {_esc(category_label)} · {_esc(severity_label)} · {_fmt_int(finding.get('filings_spanned', 0))} filings ·
        {_fmt_int(finding.get('year_span', 0))}y span
        {verified_badge}
      </div>
    </div>
  </td>
  {cells}
</tr>\n"""
    detail = _detail_row(finding, detail_id, len(years) + 1)
    stats = {
        "verified": verified,
        "cross_form": cross_form,
        "category": category,
        "severity": severity,
    }
    return row, detail, stats


def _kpi(label: str, value: str, sub: str = "", tone: str = "") -> str:
    tone_class = f" kpi-{tone}" if tone else ""
    return f"""\
<div class="kpi{tone_class}">
  <div class="kpi-label">{_esc(label)}</div>
  <div class="kpi-value">{value}</div>
  <div class="kpi-sub">{sub}</div>
</div>\n"""


def _comparison_panel(comparison: dict[str, Any] | None) -> str:
    if not comparison:
        return """\
<section class="panel" id="comparison">
  <div class="panel-head">
    <h2>Savant vs 64K RAG</h2>
    <span class="panel-kicker">controlled baseline</span>
  </div>
  <p class="muted">Run <code>filing-drift baseline</code> to populate the
  full-archive versus 64K retrieval comparison on this corpus.</p>
</section>\n"""

    full = comparison.get("savant_full", {}) or {}
    rag = comparison.get("rag_64k", {}) or {}
    recall = comparison.get("recall", 0.0)
    precision = comparison.get("precision", 0.0)
    missed = comparison.get("missed_finding_ids", []) or []

    rows = [
        ("Findings verified", _fmt_int(full.get("findings_verified", 0)), _fmt_int(rag.get("findings_verified", 0))),
        ("Verified rate", _pct(full.get("verified_rate", 0.0)), _pct(rag.get("verified_rate", 0.0))),
        ("Evidence items", _fmt_int(full.get("evidence_total", 0)), _fmt_int(rag.get("evidence_total", 0))),
        ("Exact quotes", _fmt_int(full.get("evidence_exact", 0)), _fmt_int(rag.get("evidence_exact", 0))),
        ("Normalized quotes", _fmt_int(full.get("evidence_normalized", 0)), _fmt_int(rag.get("evidence_normalized", 0))),
        ("Anchor-only quotes", _fmt_int(full.get("evidence_substring_anchor", 0)), _fmt_int(rag.get("evidence_substring_anchor", 0))),
        ("Missing quotes", _fmt_int(full.get("evidence_missing", 0)), _fmt_int(rag.get("evidence_missing", 0))),
        ("Quote accuracy", _pct(full.get("quote_accuracy", 0.0), 1), _pct(rag.get("quote_accuracy", 0.0), 1)),
        ("Cross-form findings", _fmt_int(full.get("cross_form_findings", 0)), _fmt_int(rag.get("cross_form_findings", 0))),
        ("Max year span", f"{_fmt_int(full.get('max_year_span', 0))}y", f"{_fmt_int(rag.get('max_year_span', 0))}y"),
        ("Context tokens", _fmt_int(full.get("tokens_in_request", 0)), _fmt_int(rag.get("context_tokens", rag.get("tokens_in_request", 0)))),
        ("Latency", f"{float(full.get('elapsed_s') or 0.0):.1f}s", f"{float(rag.get('elapsed_s') or 0.0):.1f}s"),
    ]
    row_html = "".join(
        f"<tr><th>{_esc(label)}</th><td>{full_value}</td><td>{rag_value}</td></tr>"
        for label, full_value, rag_value in rows
    )
    missed_html = (
        '<p class="muted small">Full-context findings not matched by the 64K run: '
        + ", ".join(_esc(item) for item in missed)
        + "</p>"
        if missed
        else ""
    )
    return f"""\
<section class="panel" id="comparison">
  <div class="panel-head">
    <h2>Savant vs 64K RAG</h2>
    <span class="panel-kicker">controlled baseline · same corpus · same prompt · same verifier</span>
  </div>
  <div class="recall-hero">
    <div>
      <div class="recall-label">Verified-finding recall on the 64K baseline</div>
      <div class="recall-value">{_pct(recall, 1)}</div>
    </div>
    <div class="recall-bar"><span style="width:{max(0.0, min(1.0, float(recall))) * 100:.1f}%"></span></div>
    <div class="recall-meta">Precision {_pct(precision, 1)} · {_fmt_int(full.get('findings_verified', 0))} full-context findings verified</div>
  </div>
  <div class="table-wrap">
    <table class="comparison-table">
      <thead>
        <tr><th>Metric</th><th>Full archive · Savant</th><th>64K BM25 + TF-IDF RAG</th></tr>
      </thead>
      <tbody>{row_html}</tbody>
    </table>
  </div>
  {missed_html}
  <p class="muted small">A 64K retriever can surface passages that look similar to an
  audit query. It cannot retrieve a clause that is absent from a later filing, which is
  the evidence a removal finding needs. The comparison is descriptive, not a
  performance guarantee.</p>
</section>\n"""


def _method_panel() -> str:
    return """\
<section class="panel" id="method">
  <div class="panel-head">
    <h2>Method &amp; verification</h2>
    <span class="panel-kicker">mechanical, reproducible, offline-safe</span>
  </div>
  <div class="method-grid">
    <div>
      <h3>Every quote is checked</h3>
      <p>The verifier re-reads the cleaned SEC filing text and searches each
      citation in three ways: exact substring, normalized substring (collapsed
      whitespace, folded punctuation, case-insensitive), and a longest
      contiguous word-run anchor covering at least 60% of the quote. Exact
      character offsets, accession numbers, filing dates, and direct
      <code>sec.gov</code> archive URLs are attached to every match.</p>
    </div>
    <div>
      <h3>Why the whole archive</h3>
      <p>A reworded risk factor can be found by retrieval. A removed risk factor
      cannot: the evidence is an absence in a later filing plus the earlier
      clause that is no longer present. The full-context request keeps every
      year and every form in view at once, so the comparison is not limited to
      the top-ranked passages of a single query.</p>
    </div>
    <div>
      <h3>Neutral by construction</h3>
      <p>Findings describe textual differences with factual verbs: removed,
      reworded, first appears, revised, added, expanded, narrowed, met, not met.
      The report does not infer intent or motive, does not characterize any
      difference as improper, and includes no company logos or endorsement. It
      is not investment advice.</p>
    </div>
  </div>
</section>\n"""


def render_dashboard(
    report: Any,
    *,
    comparison: dict[str, Any] | None = None,
    manifest: Any = None,
    title: str | None = None,
) -> str:
    """Render a complete, self-contained disclosure-drift HTML dashboard."""

    report_dict = _as_report_dict(report)
    stats = report_dict.get("stats", {}) or {}
    findings = list(report_dict.get("findings", []) or [])
    manifest_dict = _as_manifest_dict(manifest)
    if not manifest_dict:
        manifest_dict = report_dict.get("manifest_summary", {}) or {}

    company = str(
        report_dict.get("company")
        or stats.get("company")
        or manifest_dict.get("company")
        or "Public company"
    )
    ticker = str(
        report_dict.get("ticker")
        or stats.get("ticker")
        or manifest_dict.get("ticker")
        or ""
    )

    years: set[int] = set()
    for year in report_dict.get("years_covered", []) or []:
        try:
            years.add(int(year))
        except (TypeError, ValueError):
            pass
    for year in stats.get("years_covered", []) or []:
        try:
            years.add(int(year))
        except (TypeError, ValueError):
            pass
    for filing in manifest_dict.get("filings", []) or []:
        try:
            value = int(filing.get("fiscal_year", 0) or 0)
        except (TypeError, ValueError):
            value = 0
        if value:
            years.add(value)
    for finding in findings:
        for evidence in finding.get("evidence", []) or []:
            try:
                value = int(evidence.get("fiscal_year", 0) or 0)
            except (TypeError, ValueError):
                value = 0
            if value:
                years.add(value)
    year_columns = sorted(years)
    if not year_columns:
        year_columns = [0]

    findings_verified = int(
        stats.get(
            "findings_verified",
            sum(1 for finding in findings if finding.get("verified")),
        )
        or 0
    )
    findings_total = int(stats.get("findings_total", len(findings)) or 0)
    hallucinated_rate = float(stats.get("hallucinated_quote_rate", 0.0) or 0.0)
    max_year_span = int(
        stats.get(
            "max_year_span",
            max(
                (int(finding.get("year_span", 0) or 0) for finding in findings),
                default=0,
            ),
        )
        or 0
    )
    cross_form = int(
        stats.get(
            "cross_form_findings",
            sum(1 for finding in findings if finding.get("cross_form")),
        )
        or 0
    )
    filings_count = int(
        stats.get(
            "filings_count",
            len(manifest_dict.get("filings", []) or []),
        )
        or 0
    )
    total_tokens = int(
        stats.get("request_tokens")
        or stats.get("packed_tokens")
        or stats.get("total_tokens")
        or manifest_dict.get("packed_tokens")
        or manifest_dict.get("total_tokens")
        or 0
    )
    recall = float((comparison or {}).get("recall", 0.0) or 0.0)

    if year_columns and year_columns[0]:
        years_label = f"FY{year_columns[0]}–FY{year_columns[-1]}"
    else:
        years_label = "multi-year"

    title_text = title or f"{company} — Multi-Year Disclosure Drift"
    matrix_rows: list[str] = []
    detail_rows: list[str] = []
    category_values: set[str] = set()
    severity_values: set[str] = set()
    for index, finding in enumerate(findings):
        row, detail, row_stats = _finding_row(finding, index, year_columns)
        matrix_rows.append(row)
        detail_rows.append(detail)
        if row_stats["category"]:
            category_values.add(row_stats["category"])
        if row_stats["severity"]:
            severity_values.add(row_stats["severity"])

    category_options = "".join(
        f'<option value="{_esc(value)}">{_esc(CATEGORY_LABELS.get(value, value))}</option>'
        for value in sorted(category_values)
    )
    severity_options = "".join(
        f'<option value="{_esc(value)}">{_esc(SEVERITY_LABELS.get(value, value))}</option>'
        for value in sorted(severity_values)
    )
    year_headers = "".join(
        f'<th class="year-head">FY{_esc(year) if year else "—"}</th>'
        for year in year_columns
    )

    kpis = "".join(
        [
            _kpi(
                "Company & years covered",
                _esc(company),
                f"{_esc(ticker)} · {_esc(years_label)}",
            ),
            _kpi(
                "SEC filings & tokens in 1 request",
                f"{_fmt_int(filings_count)} filings",
                f"{_fmt_int(total_tokens)} tokens · one long-context request",
            ),
            _kpi(
                "Verified changes",
                f"{_fmt_int(findings_verified)} / {_fmt_int(findings_total)}",
                f"{_pct(hallucinated_rate, 1)} hallucinated quotes",
                tone="ok" if hallucinated_rate == 0 else "warn",
            ),
            _kpi(
                "Max year span",
                f"{_fmt_int(max_year_span)} years",
                "earliest to latest verified quote",
            ),
            _kpi(
                "Cross-form links",
                f"{_fmt_int(cross_form)} findings",
                "10-K ↔ DEF 14A",
            ),
            _kpi(
                "Savant vs 64K RAG recall",
                f"100% / {_pct(recall, 0)}" if comparison else "—",
                "verified-finding recall" if comparison else "run the baseline to compare",
            ),
        ]
    )

    comparison_html = _comparison_panel(comparison)
    method_html = _method_panel()

    return f"""\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title_text)}</title>
<style>
:root {{
  --bg: #080d18;
  --bg-2: #0c1424;
  --panel: #101a2e;
  --panel-2: #14213a;
  --line: #223352;
  --line-soft: #1a2944;
  --text: #e8eef8;
  --muted: #8ea2bf;
  --muted-2: #6b7f9d;
  --blue: #60a5fa;
  --blue-bg: rgba(96, 165, 250, 0.14);
  --amber: #fbbf24;
  --amber-bg: rgba(251, 191, 36, 0.14);
  --rose: #fb7185;
  --rose-bg: rgba(251, 113, 133, 0.14);
  --purple: #c084fc;
  --purple-bg: rgba(192, 132, 252, 0.14);
  --green: #34d399;
  --green-bg: rgba(52, 211, 153, 0.14);
  --teal: #2dd4bf;
  --teal-bg: rgba(45, 212, 191, 0.14);
  --slate: #94a3b8;
  --slate-bg: rgba(148, 163, 184, 0.13);
  --shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
  --radius: 16px;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  min-height: 100vh;
  color: var(--text);
  background:
    radial-gradient(1100px 600px at 8% -10%, rgba(56, 189, 248, 0.12), transparent 60%),
    radial-gradient(900px 550px at 100% 0%, rgba(168, 85, 247, 0.10), transparent 55%),
    linear-gradient(180deg, var(--bg) 0%, var(--bg-2) 45%, #070b13 100%);
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 15px;
  line-height: 1.55;
}}
a {{ color: var(--blue); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.86em; }}
.wrap {{ width: min(1480px, 96vw); margin: 0 auto; }}
.hero {{ padding: 52px 0 22px; }}
.eyebrow {{
  display: inline-flex; align-items: center; gap: 8px;
  color: var(--teal); font-size: 12px; font-weight: 700;
  letter-spacing: 0.14em; text-transform: uppercase;
}}
.eyebrow::before {{ content: ""; width: 26px; height: 1px; background: var(--teal); display: inline-block; }}
h1 {{ margin: 12px 0 8px; font-size: clamp(32px, 4.4vw, 62px); line-height: 1.04; letter-spacing: -0.03em; }}
h1 .ticker {{ color: var(--teal); font-weight: 500; font-size: 0.52em; letter-spacing: 0.02em; vertical-align: middle; }}
.dek {{ max-width: 930px; color: var(--muted); font-size: 17px; margin: 0; }}
.kpis {{
  display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 12px; margin: 26px 0 8px;
}}
.kpi {{
  background: linear-gradient(160deg, rgba(20, 33, 58, 0.95), rgba(16, 26, 46, 0.95));
  border: 1px solid var(--line-soft); border-radius: 14px; padding: 15px 16px;
  box-shadow: 0 10px 26px rgba(0,0,0,0.18);
}}
.kpi-label {{ color: var(--muted-2); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; min-height: 28px; }}
.kpi-value {{ font-size: 21px; font-weight: 700; letter-spacing: -0.02em; margin-top: 5px; }}
.kpi-sub {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
.kpi-ok .kpi-value {{ color: var(--green); }}
.kpi-warn .kpi-value {{ color: var(--amber); }}
.panel {{
  background: linear-gradient(180deg, rgba(16, 26, 46, 0.92), rgba(12, 20, 36, 0.92));
  border: 1px solid var(--line); border-radius: var(--radius); padding: 22px;
  margin: 18px 0; box-shadow: var(--shadow);
}}
.panel-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 18px; margin-bottom: 14px; }}
.panel h2 {{ margin: 0; font-size: 21px; letter-spacing: -0.01em; }}
.panel h3 {{ margin: 0 0 8px; font-size: 15px; }}
.panel-kicker {{ color: var(--muted-2); font-size: 12px; }}
.filters {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px;
  padding: 12px; border: 1px solid var(--line-soft); border-radius: 12px;
  background: rgba(8, 13, 24, 0.45); margin-bottom: 14px;
}}
.filters label {{ color: var(--muted); font-size: 12px; display: inline-flex; align-items: center; gap: 7px; }}
.filters select, .filters input[type="checkbox"] {{
  accent-color: var(--teal); background: var(--panel-2); color: var(--text);
  border: 1px solid var(--line); border-radius: 8px; padding: 6px 8px; font: inherit; font-size: 12px;
}}
.filters input[type="checkbox"] {{ width: 15px; height: 15px; padding: 0; }}
.filter-actions {{ margin-left: auto; display: flex; gap: 8px; align-items: center; }}
.btn {{
  border: 1px solid var(--line); background: var(--panel-2); color: var(--text);
  border-radius: 8px; padding: 6px 10px; font: inherit; font-size: 12px; cursor: pointer;
}}
.btn:hover {{ border-color: var(--teal); color: var(--teal); }}
.count {{ color: var(--muted-2); font-size: 12px; }}
.table-wrap {{ overflow-x: auto; border-radius: 12px; border: 1px solid var(--line-soft); }}
table {{ border-collapse: separate; border-spacing: 0; width: 100%; }}
.matrix {{ min-width: 1050px; }}
.matrix th, .matrix td {{ padding: 10px 9px; border-bottom: 1px solid var(--line-soft); vertical-align: middle; }}
.matrix thead th {{
  position: sticky; top: 0; z-index: 2; background: #0e1729; color: var(--muted-2);
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; text-align: center;
}}
.matrix thead th.finding-col {{ text-align: left; min-width: 280px; max-width: 340px; }}
.matrix tbody tr.finding-row {{ cursor: pointer; transition: background 0.15s ease; }}
.matrix tbody tr.finding-row:hover {{ background: rgba(96, 165, 250, 0.055); }}
.matrix tbody tr.finding-row:focus-within {{ background: rgba(45, 212, 191, 0.06); }}
.finding-cell {{ display: flex; gap: 9px; align-items: flex-start; min-width: 280px; max-width: 340px; }}
.finding-main {{ min-width: 0; }}
.finding-line {{ display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }}
.finding-id {{ color: var(--teal); font-size: 11px; font-weight: 700; letter-spacing: 0.06em; }}
.finding-title {{ font-weight: 650; font-size: 14px; }}
.finding-meta {{ color: var(--muted-2); font-size: 11px; margin-top: 3px; }}
.cat-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 999px; margin-right: 5px; background: var(--slate); }}
.cat-target_revision {{ background: var(--amber); }}
.cat-risk_language_change {{ background: var(--blue); }}
.cat-metric_definition_change {{ background: var(--teal); }}
.cat-filing_proxy_comparison {{ background: var(--purple); }}
.row-toggle {{
  border: 1px solid transparent; background: transparent; color: var(--muted-2);
  font-size: 20px; line-height: 1; cursor: pointer; padding: 1px 5px; border-radius: 6px;
  transition: transform 0.16s ease, color 0.16s ease;
}}
.finding-row.open .row-toggle {{ transform: rotate(90deg); color: var(--teal); }}
.row-toggle:hover {{ color: var(--teal); background: rgba(45, 212, 191, 0.08); }}
.matrix-cell {{ text-align: center; min-width: 80px; }}
.matrix-empty {{ text-align: center; color: #334155; }}
.pill-wrap {{ display: inline-flex; flex-direction: column; align-items: center; gap: 2px; margin: 2px; cursor: pointer; }}
.pill {{
  display: inline-flex; align-items: center; justify-content: center;
  border-radius: 999px; padding: 3px 7px; font-size: 10.5px; font-weight: 650;
  letter-spacing: 0.01em; white-space: nowrap; border: 1px solid transparent;
}}
.pill-with-form {{ padding-right: 7px; }}
.pill-form {{ color: var(--muted-2); font-size: 9px; letter-spacing: 0.08em; text-transform: uppercase; }}
.pill-blue {{ color: #bfdbfe; background: var(--blue-bg); border-color: rgba(96,165,250,0.32); }}
.pill-amber {{ color: #fde68a; background: var(--amber-bg); border-color: rgba(251,191,36,0.32); }}
.pill-rose {{ color: #fecdd3; background: var(--rose-bg); border-color: rgba(251,113,133,0.32); }}
.pill-purple {{ color: #e9d5ff; background: var(--purple-bg); border-color: rgba(192,132,252,0.32); }}
.pill-green {{ color: #bbf7d0; background: var(--green-bg); border-color: rgba(52,211,153,0.32); }}
.pill-teal {{ color: #99f6e4; background: var(--teal-bg); border-color: rgba(45,212,191,0.32); }}
.pill-slate {{ color: #cbd5e1; background: var(--slate-bg); border-color: rgba(148,163,184,0.26); }}
.mini-badge {{ display: inline-block; margin-left: 7px; padding: 1px 6px; border-radius: 999px; font-size: 9px; text-transform: uppercase; letter-spacing: 0.06em; }}
.mini-ok {{ color: var(--green); background: var(--green-bg); }}
.mini-warn {{ color: var(--amber); background: var(--amber-bg); }}
.detail-row > td {{ padding: 0; background: rgba(6, 10, 18, 0.55); }}
.detail-shell {{ padding: 18px 18px 22px; border-left: 3px solid rgba(45, 212, 191, 0.55); }}
.detail-head {{ display: flex; justify-content: space-between; gap: 18px; align-items: flex-start; }}
.detail-eyebrow {{ color: var(--teal); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; }}
.detail-head h3 {{ margin: 4px 0 2px; font-size: 19px; }}
.detail-topic {{ color: var(--muted); font-size: 12px; }}
.detail-stats {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; color: var(--muted-2); font-size: 11px; }}
.detail-stats span {{ border: 1px solid var(--line-soft); border-radius: 999px; padding: 3px 8px; }}
.detail-explanation {{ margin: 12px 0 4px; max-width: 1100px; }}
.detail-summary {{ margin: 0 0 4px; color: var(--muted); max-width: 1100px; }}
.diff-note {{ color: var(--muted-2); font-size: 12px; margin: 10px 0 2px; }}
.diff-ins {{ color: #86efac; background: rgba(52, 211, 153, 0.12); border-radius: 4px; padding: 0 3px; text-decoration: none; }}
.diff-del {{ color: #fda4af; background: rgba(251, 113, 133, 0.10); border-radius: 4px; padding: 0 3px; }}
.quote-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 12px; margin-top: 12px;
}}
.quote-card {{
  background: linear-gradient(180deg, rgba(20, 33, 58, 0.86), rgba(13, 22, 39, 0.9));
  border: 1px solid var(--line); border-radius: 12px; padding: 14px; min-width: 0;
}}
.quote-missing {{ border-color: rgba(251, 113, 133, 0.45); }}
.quote-head {{ display: flex; justify-content: space-between; gap: 10px; align-items: flex-start; }}
.quote-filing {{ font-weight: 700; font-size: 13px; letter-spacing: 0.01em; }}
.quote-meta {{ color: var(--muted-2); font-size: 10.5px; margin-top: 3px; line-height: 1.5; }}
.meta-form {{ color: var(--teal); }}
.quote-text {{
  margin: 12px 0 10px; padding: 11px 12px; border-left: 3px solid rgba(96, 165, 250, 0.55);
  background: rgba(8, 13, 24, 0.42); border-radius: 0 8px 8px 0; font-size: 13px; color: #dbe7f7;
}}
.quote-foot {{ display: flex; flex-wrap: wrap; gap: 7px 10px; align-items: center; color: var(--muted-2); font-size: 10.5px; }}
.badge {{ border-radius: 999px; padding: 2px 7px; font-size: 9px; font-weight: 750; letter-spacing: 0.05em; }}
.badge-exact {{ color: var(--green); background: var(--green-bg); border: 1px solid rgba(52,211,153,0.32); }}
.badge-normalized {{ color: var(--blue); background: var(--blue-bg); border: 1px solid rgba(96,165,250,0.32); }}
.badge-anchor {{ color: var(--amber); background: var(--amber-bg); border: 1px solid rgba(251,191,36,0.32); }}
.badge-missing {{ color: var(--rose); background: var(--rose-bg); border: 1px solid rgba(251,113,133,0.32); }}
.accession {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
.sec-link {{ margin-left: auto; font-weight: 650; }}
.muted {{ color: var(--muted); }}
.small {{ font-size: 12px; }}
.context {{ margin: 8px 0 10px; color: var(--muted-2); font-size: 11px; }}
.context summary {{ cursor: pointer; color: var(--muted); }}
.context code {{ display: block; margin-top: 7px; padding: 9px; background: rgba(8,13,24,0.55); border-radius: 8px; white-space: pre-wrap; word-break: break-word; }}
.recall-hero {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: center; padding: 16px; border: 1px solid var(--line-soft); border-radius: 12px; background: rgba(8,13,24,0.38); margin-bottom: 14px; }}
.recall-label {{ color: var(--muted-2); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; }}
.recall-value {{ font-size: 34px; font-weight: 750; letter-spacing: -0.03em; color: var(--teal); }}
.recall-bar {{ height: 12px; border-radius: 999px; background: #17233c; overflow: hidden; border: 1px solid var(--line-soft); }}
.recall-bar span {{ display: block; height: 100%; background: linear-gradient(90deg, #2dd4bf, #60a5fa); border-radius: inherit; }}
.recall-meta {{ grid-column: 1 / -1; color: var(--muted-2); font-size: 12px; }}
.comparison-table th, .comparison-table td {{ padding: 10px 12px; border-bottom: 1px solid var(--line-soft); text-align: left; font-size: 13px; }}
.comparison-table thead th {{ color: var(--muted-2); font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; }}
.comparison-table tbody th {{ color: var(--muted); font-weight: 500; }}
.comparison-table td:last-child {{ color: #d8e3f5; }}
.method-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; }}
.method-grid p {{ margin: 0; color: var(--muted); font-size: 13px; }}
footer {{
  color: var(--muted-2); font-size: 12px; padding: 24px 0 46px; border-top: 1px solid var(--line-soft); margin-top: 24px;
}}
footer strong {{ color: var(--muted); }}
@media (max-width: 1180px) {{
  .kpis {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .method-grid {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 720px) {{
  .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .recall-hero {{ grid-template-columns: 1fr; }}
  .panel {{ padding: 16px; }}
  .detail-head {{ flex-direction: column; }}
}}
@media print {{
  body {{ background: #fff; color: #111; }}
  .panel, .kpi, .quote-card {{ box-shadow: none; }}
  .filters, .row-toggle {{ display: none; }}
  .detail-row {{ display: table-row !important; }}
}}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="eyebrow">SEC EDGAR multi-year disclosure audit</div>
    <h1>{_esc(company)} <span class="ticker">{_esc(ticker)}</span></h1>
    <p class="dek">{_esc(filings_count)} filings · {_fmt_int(total_tokens)} tokens in one
    SubQ Savant request · every cited quote mechanically checked against the raw
    cleaned SEC text.</p>
    <div class="kpis">{kpis}</div>
  </header>

  <section class="panel" id="matrix-panel">
    <div class="panel-head">
      <h2>{_esc(year_columns[0])} → {_esc(year_columns[-1])} Disclosure Drift Matrix</h2>
      <span class="panel-kicker">rows are verified findings · columns are fiscal years</span>
    </div>
    <div class="filters" role="group" aria-label="Finding filters">
      <label>Category
        <select id="filter-category" aria-label="Filter by category">
          <option value="all">All categories</option>
          {category_options}
        </select>
      </label>
      <label>Severity
        <select id="filter-severity" aria-label="Filter by severity">
          <option value="all">All severities</option>
          {severity_options}
        </select>
      </label>
      <label><input type="checkbox" id="filter-cross-form"> 10-K ↔ DEF 14A only</label>
      <label><input type="checkbox" id="filter-verified" checked> Verified only</label>
      <div class="filter-actions">
        <span class="count" id="filter-count">{_fmt_int(len(findings))} findings</span>
        <button class="btn" type="button" id="expand-all">Expand all</button>
        <button class="btn" type="button" id="collapse-all">Collapse all</button>
      </div>
    </div>
    <div class="table-wrap">
      <table class="matrix" id="drift-matrix">
        <thead>
          <tr>
            <th class="finding-col">Verified finding</th>
            {year_headers}
          </tr>
        </thead>
        <tbody>
          {''.join(matrix_rows)}
          {''.join(detail_rows)}
        </tbody>
      </table>
    </div>
    <p class="muted small">Click any row or status pill to expand the chronological
    verified SEC excerpts. Pills summarize the status label attached to each
    evidence item; the quote is the source of truth.</p>
  </section>

  {comparison_html}
  {method_html}

  <footer>
    <strong>filing-drift</strong> · public SEC EDGAR filings · textual comparison only.
    This report describes differences in public filings; it does not infer intent or
    motive, does not characterize any difference as improper, and is not investment
    advice. No company logos or endorsement are included.
    {' · generated ' + _esc(report_dict.get('generated_utc', '')) if report_dict.get('generated_utc') else ''}
  </footer>
</div>

<script>
(function () {{
  "use strict";
  var rows = Array.prototype.slice.call(document.querySelectorAll("tr.finding-row"));
  var category = document.getElementById("filter-category");
  var severity = document.getElementById("filter-severity");
  var crossForm = document.getElementById("filter-cross-form");
  var verifiedOnly = document.getElementById("filter-verified");
  var countLabel = document.getElementById("filter-count");

  function detailFor(row) {{
    return document.getElementById(row.getAttribute("data-detail"));
  }}

  function setOpen(row, open) {{
    var detail = detailFor(row);
    if (!detail) return;
    detail.hidden = !open;
    row.classList.toggle("open", open);
    var button = row.querySelector(".row-toggle");
    if (button) button.setAttribute("aria-expanded", open ? "true" : "false");
  }}

  function toggle(row) {{
    if (row.hidden) return;
    var detail = detailFor(row);
    if (!detail) return;
    setOpen(row, detail.hidden);
  }}

  function applyFilters() {{
    var cat = category ? category.value : "all";
    var sev = severity ? severity.value : "all";
    var cross = crossForm && crossForm.checked;
    var verified = verifiedOnly && verifiedOnly.checked;
    var shown = 0;
    rows.forEach(function (row) {{
      var visible = true;
      if (cat !== "all" && row.getAttribute("data-category") !== cat) visible = false;
      if (sev !== "all" && row.getAttribute("data-severity") !== sev) visible = false;
      if (cross && row.getAttribute("data-cross-form") !== "1") visible = false;
      if (verified && row.getAttribute("data-verified") !== "1") visible = false;
      row.hidden = !visible;
      if (!visible) setOpen(row, false);
      if (visible) shown += 1;
    }});
    if (countLabel) countLabel.textContent = shown + " findings";
  }}

  rows.forEach(function (row) {{
    row.addEventListener("click", function (event) {{
      if (event.target.closest("a, button, select, input, label")) {{
        if (event.target.closest(".row-toggle")) toggle(row);
        return;
      }}
      toggle(row);
    }});
    row.addEventListener("keydown", function (event) {{
      if (event.key === "Enter" || event.key === " ") {{
        event.preventDefault();
        toggle(row);
      }}
    }});
    row.setAttribute("tabindex", "0");
  }});

  document.querySelectorAll("[data-toggle]").forEach(function (node) {{
    if (node.classList.contains("row-toggle")) return;
    node.addEventListener("click", function (event) {{
      event.stopPropagation();
      var row = node.closest("tr.finding-row");
      if (row) toggle(row);
    }});
  }});

  [category, severity, crossForm, verifiedOnly].forEach(function (node) {{
    if (node) node.addEventListener("change", applyFilters);
  }});

  var expandAll = document.getElementById("expand-all");
  if (expandAll) expandAll.addEventListener("click", function () {{
    rows.forEach(function (row) {{ if (!row.hidden) setOpen(row, true); }});
  }});
  var collapseAll = document.getElementById("collapse-all");
  if (collapseAll) collapseAll.addEventListener("click", function () {{
    rows.forEach(function (row) {{ setOpen(row, false); }});
  }});

  applyFilters();
}})();
</script>
</body>
</html>
"""


def write_dashboard(
    path: str | Path,
    report: Any,
    *,
    comparison: dict[str, Any] | None = None,
    manifest: Any = None,
    title: str | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_dashboard(
            report, comparison=comparison, manifest=manifest, title=title
        ),
        encoding="utf-8",
    )
    return path


__all__ = ["render_dashboard", "write_dashboard"]
