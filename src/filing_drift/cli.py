"""Command-line interface for filing-drift.

Subcommands
-----------
``fetch``    download and clean a company's multi-year 10-K / DEF 14A archive
``pack``     pack the clean corpus into one paragraph-indexed request
``audit``    send the packed archive to Savant and verify every citation
``baseline`` run the controlled 64K BM25 + TF-IDF RAG baseline
``verify``   re-run verification on a saved findings JSON
``render``   render the zero-CDN interactive HTML dashboard
``compare``  print/save the full-context versus 64K comparison
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .baseline import (
    BaselineResult,
    compare_reports,
    load_report,
    run_baseline,
)
from .edgar import (
    DEFAULT_FORMS,
    DEFAULT_USER_AGENT,
    EDGARClient,
    FilingManifest,
    pack_filings,
)
from .prompts import build_audit_prompt
from .report import write_dashboard
from .savant import call_savant, count_o200k_tokens, extract_json_payload
from .verify import VerificationReport, verify_findings

console = Console()


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def _out_dir(manifest_path: str | Path, explicit: str | None) -> Path:
    return Path(explicit) if explicit else Path(manifest_path).parent


def _packed_path(
    manifest: FilingManifest,
    manifest_path: str | Path,
    explicit: str | None,
) -> Path:
    if explicit:
        return Path(explicit)
    if manifest.packed_corpus_path:
        return manifest.resolve_path(manifest.packed_corpus_path)
    return Path(manifest_path).parent / "packed_corpus.txt"


def _print_verification_summary(report: VerificationReport, title: str) -> None:
    stats = report.stats
    table = Table(title=title, show_header=False, box=None)
    table.add_column("Metric", style="dim")
    table.add_column("Value", style="bold")
    table.add_row("Company", f"{report.company} ({report.ticker})")
    table.add_row(
        "Findings verified",
        f"{stats.get('findings_verified', 0)} / {stats.get('findings_total', 0)}",
    )
    table.add_row("Evidence items", str(stats.get("evidence_total", 0)))
    table.add_row(
        "Quote match",
        f"exact {stats.get('evidence_exact', 0)} · "
        f"normalized {stats.get('evidence_normalized', 0)} · "
        f"anchor {stats.get('evidence_substring_anchor', 0)} · "
        f"missing {stats.get('evidence_missing', 0)}",
    )
    table.add_row(
        "Hallucinated quote rate",
        f"{float(stats.get('hallucinated_quote_rate', 0.0)) * 100:.1f}%",
    )
    table.add_row("Max year span", str(stats.get("max_year_span", 0)))
    table.add_row("Cross-form findings", str(stats.get("cross_form_findings", 0)))
    console.print(table)


def cmd_fetch(args: argparse.Namespace) -> int:
    ticker = args.ticker.upper().strip()
    out = Path(args.out or f"runs/{ticker}/manifest.json")
    cache_dir = Path(args.cache_dir or "data/edgar")
    console.print(
        f"[bold]Fetching[/bold] {ticker} · {args.years} annual reports + proxies "
        f"· cache {cache_dir}"
    )
    with EDGARClient(
        cache_dir=cache_dir,
        user_agent=args.user_agent,
    ) as client:
        with console.status("[cyan]Resolving CIK and downloading filings…"):
            archive = client.fetch_archive(
                ticker, years=args.years, forms=tuple(args.forms)
            )
        manifest = archive.to_manifest(target_tokens=args.target_tokens)
        manifest.save(out)

    table = Table(title=f"{archive.company} ({archive.ticker})", box=None)
    table.add_column("Filing", style="cyan")
    table.add_column("Form")
    table.add_column("Filed")
    table.add_column("FY", justify="right")
    table.add_column("Paragraphs", justify="right")
    table.add_column("Tokens", justify="right")
    for filing in archive.filings:
        table.add_row(
            filing.filing_id,
            filing.form,
            filing.filing_date,
            str(filing.fiscal_year),
            str(filing.paragraph_count),
            f"{filing.tokens:,}",
        )
    console.print(table)
    console.print(
        f"[green]Manifest written[/green] {out} · "
        f"{len(archive.filings)} filings · {manifest.total_tokens:,} clean tokens"
    )
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest = FilingManifest.load(manifest_path)
    out_dir = _out_dir(manifest_path, args.out_dir)
    packed_path = Path(args.packed_text) if args.packed_text else out_dir / "packed_corpus.txt"
    manifest_out = Path(args.manifest_out) if args.manifest_out else manifest_path
    result = pack_filings(
        manifest.filings,
        target_tokens=args.target_tokens,
        company=manifest.company,
        ticker=manifest.ticker,
        cik=manifest.cik,
        manifest_path=manifest_out,
        packed_text_path=packed_path,
    )
    packed = result.manifest
    ratio = (
        packed.packed_tokens / packed.total_tokens
        if packed.total_tokens
        else 1.0
    )
    console.print(
        Panel.fit(
            f"[bold]{packed.company}[/bold] ({packed.ticker})\n"
            f"{len(packed.filings)} filings · {packed.total_tokens:,} clean tokens\n"
            f"Packed: {packed.packed_tokens:,} tokens "
            f"({ratio * 100:.1f}% of clean corpus)\n"
            f"Target: {packed.target_tokens:,} · "
            f"truncated: {packed.truncated}",
            title="Pack complete",
        )
    )
    table = Table(box=None)
    table.add_column("Filing", style="cyan")
    table.add_column("Form")
    table.add_column("FY", justify="right")
    table.add_column("Selected", justify="right")
    table.add_column("Tokens", justify="right")
    for filing in packed.filings:
        table.add_row(
            filing.filing_id,
            filing.form,
            str(filing.fiscal_year),
            f"{filing.selected_paragraph_count}/{filing.paragraph_count}",
            f"{filing.selected_tokens:,}",
        )
    console.print(table)
    console.print(
        f"[green]Packed corpus[/green] {result.packed_text_path}\n"
        f"[green]Manifest[/green] {result.manifest_path}"
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest = FilingManifest.load(manifest_path)
    packed_path = _packed_path(manifest, manifest_path, args.packed_text)
    if not packed_path.exists():
        console.print(
            f"[red]Packed corpus not found:[/red] {packed_path}. "
            "Run `filing-drift pack` first."
        )
        return 1
    packed_text = packed_path.read_text(encoding="utf-8")
    prompt = build_audit_prompt(
        manifest,
        packed_text,
        min_findings=args.min_findings,
        max_findings=args.max_findings,
    )
    out_dir = _out_dir(manifest_path, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = Path(args.raw_out) if args.raw_out else out_dir / "savant_response.json"
    findings_path = Path(args.findings_out) if args.findings_out else out_dir / "findings.json"
    report_path = Path(args.report_out) if args.report_out else out_dir / "verification.json"

    console.print(
        f"[bold]Audit[/bold] {manifest.ticker} · {len(manifest.filings)} filings · "
        f"{count_o200k_tokens(packed_text):,} packed tokens · backend {args.backend}"
    )
    with console.status("[cyan]Sending one long-context request to Savant…"):
        response = call_savant(
            prompt,
            backend=args.backend,
            model=args.model,
            replay_path=args.replay,
            timeout_s=args.timeout,
            allow_paid=args.allow_paid,
            meta={
                "ticker": manifest.ticker,
                "filings": len(manifest.filings),
                "packed_tokens": count_o200k_tokens(packed_text),
                "purpose": "filing_drift_audit",
            },
        )
    response.save(raw_path)
    payload = extract_json_payload(response.text)
    if not isinstance(payload, dict):
        payload = {"company_arc": {}, "findings": payload}
    _write_json(findings_path, payload)

    with console.status("[cyan]Verifying every citation against raw SEC text…"):
        report = verify_findings(
            payload,
            manifest,
            base_dir=manifest_path.parent,
            meta={
                "request_tokens": response.prompt_o200k_tokens,
                "context_tokens": count_o200k_tokens(packed_text),
                "elapsed_s": response.elapsed_s,
                "backend": response.backend,
                "model": response.model,
                "prompt_sha256": response.prompt_sha256,
                "packed_corpus": str(packed_path),
            },
        )
    _write_json(report_path, report.to_dict())
    _print_verification_summary(report, "Verified audit")
    console.print(
        f"[green]Raw response[/green] {raw_path}\n"
        f"[green]Findings[/green] {findings_path}\n"
        f"[green]Verification[/green] {report_path}"
    )
    return 0


def _comparison_table(comparison: dict[str, Any]) -> Table:
    full = comparison.get("savant_full", {}) or {}
    rag = comparison.get("rag_64k", {}) or {}
    table = Table(title="Savant full archive vs 64K RAG", box=None)
    table.add_column("Metric", style="dim")
    table.add_column("Full archive", justify="right")
    table.add_column("64K RAG", justify="right")
    rows = [
        ("Findings verified", "findings_verified", ""),
        ("Verified rate", "verified_rate", "pct"),
        ("Evidence items", "evidence_total", ""),
        ("Exact quotes", "evidence_exact", ""),
        ("Normalized quotes", "evidence_normalized", ""),
        ("Anchor-only quotes", "evidence_substring_anchor", ""),
        ("Missing quotes", "evidence_missing", ""),
        ("Quote accuracy", "quote_accuracy", "pct1"),
        ("Cross-form findings", "cross_form_findings", ""),
        ("Max year span", "max_year_span", ""),
        ("Context tokens", "tokens_in_request", ""),
        ("Latency (s)", "elapsed_s", "float1"),
    ]
    for label, key, kind in rows:
        left = full.get(key, 0)
        right = (
            rag.get("context_tokens", rag.get(key, 0))
            if key == "tokens_in_request"
            else rag.get(key, 0)
        )
        if kind == "pct":
            left_text = f"{float(left or 0) * 100:.0f}%"
            right_text = f"{float(right or 0) * 100:.0f}%"
        elif kind == "pct1":
            left_text = f"{float(left or 0) * 100:.1f}%"
            right_text = f"{float(right or 0) * 100:.1f}%"
        elif kind == "float1":
            left_text = f"{float(left or 0):.1f}"
            right_text = f"{float(right or 0):.1f}"
        else:
            left_text = f"{int(left or 0):,}"
            right_text = f"{int(right or 0):,}"
        table.add_row(label, left_text, right_text)
    table.add_section()
    table.add_row(
        "Recall vs full context",
        "100%",
        f"{float(comparison.get('recall', 0.0)) * 100:.1f}%",
    )
    table.add_row(
        "Precision vs full context",
        "—",
        f"{float(comparison.get('precision', 0.0)) * 100:.1f}%",
    )
    return table


def cmd_baseline(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest = FilingManifest.load(manifest_path)
    out_dir = _out_dir(manifest_path, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = Path(args.out) if args.out else out_dir / "baseline.json"
    comparison_path = out_dir / "comparison.json"

    console.print(
        f"[bold]64K RAG baseline[/bold] {manifest.ticker} · "
        f"budget {args.budget_tokens:,} tokens · backend {args.backend}"
    )
    with console.status("[cyan]Retrieving 64K chunks and auditing…"):
        result: BaselineResult = run_baseline(
            manifest,
            backend=args.backend,
            replay_path=args.replay,
            model=args.model,
            budget_tokens=args.budget_tokens,
            timeout_s=args.timeout,
            allow_paid=args.allow_paid,
        )
    result.save(baseline_path)
    verification = result.verification
    console.print(
        Panel.fit(
            f"{result.retrieved_chunks}/{result.chunks_total} chunks retrieved · "
            f"{result.context_tokens:,} context tokens\n"
            f"Findings verified: "
            f"{verification.get('stats', {}).get('findings_verified', 0)} · "
            f"quote accuracy "
            f"{float(verification.get('stats', {}).get('quote_accuracy', 0.0)) * 100:.1f}%",
            title="Baseline complete",
        )
    )

    full_report_path = (
        Path(args.full_report)
        if args.full_report
        else out_dir / "verification.json"
    )
    if full_report_path.exists():
        full = load_report(full_report_path)
        comparison = compare_reports(
            full,
            verification,
            full_meta={"tokens_in_request": full.get("stats", {}).get("request_tokens", 0)},
            baseline_meta={
                "tokens_in_request": result.context_tokens,
                "context_tokens": result.context_tokens,
                "elapsed_s": result.elapsed_s,
            },
        )
        _write_json(comparison_path, comparison)
        console.print(_comparison_table(comparison))
        console.print(f"[green]Comparison[/green] {comparison_path}")
    else:
        console.print(
            f"[yellow]No full-context verification found at[/yellow] {full_report_path}; "
            "run `filing-drift audit` and then `filing-drift compare`."
        )
    console.print(f"[green]Baseline[/green] {baseline_path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest = FilingManifest.load(manifest_path)
    payload = _read_json(args.findings)
    report = verify_findings(
        payload,
        manifest,
        base_dir=manifest_path.parent,
        meta={"source": str(args.findings)},
    )
    out = Path(args.out) if args.out else Path(args.findings).with_name(
        "verification.json"
    )
    _write_json(out, report.to_dict())
    _print_verification_summary(report, "Verification")
    console.print(f"[green]Verification[/green] {out}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    report = _read_json(args.report)
    comparison = _read_json(args.comparison) if args.comparison else None
    manifest = None
    if args.manifest:
        manifest = FilingManifest.load(args.manifest, load_text=False)
    out = Path(args.out) if args.out else Path(args.report).with_suffix(".html")
    write_dashboard(
        out,
        report,
        comparison=comparison,
        manifest=manifest,
    )
    console.print(f"[green]Dashboard[/green] {out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    full = load_report(args.full)
    baseline = load_report(args.baseline)
    comparison = compare_reports(
        full,
        baseline,
        full_meta={"tokens_in_request": full.get("stats", {}).get("request_tokens", 0)},
    )
    console.print(_comparison_table(comparison))
    if args.out:
        _write_json(args.out, comparison)
        console.print(f"[green]Comparison[/green] {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="filing-drift",
        description=(
            "Multi-year SEC EDGAR disclosure drift auditor: one long-context "
            "request, mechanically verified citations, controlled 64K RAG baseline."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"filing-drift {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch = subparsers.add_parser(
        "fetch",
        help="download and clean a company's 10-K and DEF 14A archive",
    )
    fetch.add_argument("--ticker", required=True, help="US ticker, e.g. BA or INTC")
    fetch.add_argument(
        "--years", type=int, default=7, help="most recent filings per form (default 7)"
    )
    fetch.add_argument(
        "--forms",
        nargs="+",
        default=list(DEFAULT_FORMS),
        help="forms to fetch (default: 10-K 'DEF 14A')",
    )
    fetch.add_argument(
        "--cache-dir", default="data/edgar", help="local EDGAR cache directory"
    )
    fetch.add_argument("--out", help="manifest JSON output path")
    fetch.add_argument(
        "--target-tokens",
        type=int,
        default=2_700_000,
        help="target packed token budget (default 2,700,000)",
    )
    fetch.add_argument(
        "--user-agent",
        default=None,
        help=f"SEC User-Agent header (default: {DEFAULT_USER_AGENT})",
    )
    fetch.set_defaults(func=cmd_fetch)

    pack = subparsers.add_parser(
        "pack", help="pack cleaned filings into one paragraph-indexed archive"
    )
    pack.add_argument("--manifest", required=True, help="manifest JSON from fetch")
    pack.add_argument(
        "--target-tokens",
        type=int,
        default=2_700_000,
        help="target packed token budget (default 2,700,000)",
    )
    pack.add_argument("--out-dir", help="directory for packed corpus and manifest")
    pack.add_argument("--packed-text", help="packed corpus output path")
    pack.add_argument("--manifest-out", help="updated manifest output path")
    pack.set_defaults(func=cmd_pack)

    audit = subparsers.add_parser(
        "audit", help="send the packed archive to Savant and verify citations"
    )
    audit.add_argument("--manifest", required=True, help="manifest JSON from fetch")
    audit.add_argument("--packed-text", help="packed corpus path (default from manifest)")
    audit.add_argument("--out-dir", help="directory for response, findings, verification")
    audit.add_argument("--raw-out", help="Savant response JSON path")
    audit.add_argument("--findings-out", help="parsed findings JSON path")
    audit.add_argument("--report-out", help="verification JSON path")
    audit.add_argument(
        "--backend",
        choices=["opencode", "subq-api", "replay"],
        default="opencode",
        help="Savant backend (default opencode)",
    )
    audit.add_argument("--model", help="model id override")
    audit.add_argument("--replay", help="saved response JSON for replay backend")
    audit.add_argument("--timeout", type=int, default=900, help="request timeout seconds")
    audit.add_argument(
        "--allow-paid",
        action="store_true",
        help="explicitly allow a Savant call after the free window",
    )
    audit.add_argument("--min-findings", type=int, default=12)
    audit.add_argument("--max-findings", type=int, default=18)
    audit.set_defaults(func=cmd_audit)

    baseline = subparsers.add_parser(
        "baseline", help="run the controlled 64K BM25 + TF-IDF RAG baseline"
    )
    baseline.add_argument("--manifest", required=True, help="manifest JSON from fetch")
    baseline.add_argument("--out-dir", help="directory for baseline and comparison JSON")
    baseline.add_argument("--out", help="baseline result JSON path")
    baseline.add_argument(
        "--budget-tokens",
        type=int,
        default=64_000,
        help="retrieval context budget (default 64,000)",
    )
    baseline.add_argument(
        "--backend",
        choices=["opencode", "subq-api", "replay"],
        default="opencode",
        help="Savant backend (default opencode)",
    )
    baseline.add_argument("--model", help="model id override")
    baseline.add_argument("--replay", help="saved response JSON for replay backend")
    baseline.add_argument("--timeout", type=int, default=900)
    baseline.add_argument("--allow-paid", action="store_true")
    baseline.add_argument(
        "--full-report",
        help="full-context verification JSON (default: <out-dir>/verification.json)",
    )
    baseline.set_defaults(func=cmd_baseline)

    verify = subparsers.add_parser(
        "verify", help="re-verify a saved findings JSON against the manifest"
    )
    verify.add_argument("--manifest", required=True, help="manifest JSON from fetch")
    verify.add_argument("--findings", required=True, help="findings JSON to verify")
    verify.add_argument("--out", help="verification JSON output path")
    verify.set_defaults(func=cmd_verify)

    render = subparsers.add_parser(
        "render", help="render the zero-CDN interactive HTML dashboard"
    )
    render.add_argument("--report", required=True, help="verification JSON")
    render.add_argument("--manifest", help="manifest JSON (adds filing metadata)")
    render.add_argument("--comparison", help="comparison JSON from baseline")
    render.add_argument("--out", help="HTML output path")
    render.set_defaults(func=cmd_render)

    compare = subparsers.add_parser(
        "compare", help="compare a full-context report with a 64K baseline report"
    )
    compare.add_argument("--full", required=True, help="full-context verification JSON")
    compare.add_argument("--baseline", required=True, help="baseline result or verification JSON")
    compare.add_argument("--out", help="comparison JSON output path")
    compare.set_defaults(func=cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted.[/yellow]")
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        console.print(f"[red]error:[/red] {exc}")
        return 1


__all__ = ["build_parser", "main"]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
