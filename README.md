# filing-drift

**Multi-year SEC EDGAR disclosure drift auditor.** Fetch seven years of a public
company's annual reports (`10-K`) and proxy statements (`DEF 14A`), clean the
HTML/iXBRL into paragraph-indexed text, pack the complete archive into **one**
SubQ Savant 1.4 request, and mechanically verify every cited quote against the
raw SEC filing text. A controlled 64K BM25 + TF-IDF RAG baseline runs on the
exact same corpus, model, prompt, and verifier.

> **Live interactive dashboard:** [https://shiran-yu.github.io/filing-drift/](https://shiran-yu.github.io/filing-drift/) · Offline copy: [`docs/index.html`](docs/index.html) (zero server, zero CDN, zero API key).

```text
fetch (SEC EDGAR) → pack (14 filings, 1.36M tok) → audit (1 Savant request) → verify (verbatim + sec.gov URLs) → render (HTML matrix)
                                                        └→ baseline (64K BM25+TF-IDF RAG, same model & verifier) → compare
```

## Why one 4M-token request?

A reworded risk factor can sometimes be located by keyword retrieval. A
*removed* risk factor cannot: the evidence is an earlier clause paired with its
absence in a later filing. Multi-year target revisions spanning 3–5 annual
reports and metric definition changes also split evidence across distant
filings. `filing-drift` packs the entire multi-year archive — zero truncation —
into a single SubQ Savant request, then verifies every quote deterministically
in Python against the cleaned SEC filings.

## Measured Results — Boeing Co. (`BA`, FY2019–FY2025, 14 SEC Filings)

Flagship public-domain corpus: 7 consecutive Form `10-K` annual reports
(`2020-01-31` to `2026-01-30`) plus 7 Form `DEF 14A` proxy statements
(`2020-03-13` to `2026-03-06`) downloaded directly from public SEC EDGAR
(`CIK 0000012927`, U.S. public domain, 17 U.S.C. § 105). All **29,070
paragraphs** across all 14 filings fit into **1,364,071 packed `o200k` tokens**
(`1,417,344` Savant input tokens, **zero truncation**).

Controlled ablation: **exact same model (`opencode/subq-savant-1.4-free#low`),
exact same prompt, exact same verbatim verifier** — comparing the full 14-filing
archive against 64K BM25 + TF-IDF chunk retrieval (46 of 1,168 chunks).

| Metric | SubQ Savant 1.4 (Full Archive, 1 Request) | Controlled 64K RAG Baseline (Same Model) |
|---|---:|---:|
| Context tokens | **1,366,587** (`1,417,344` Savant · 100% of 14 filings) | 51,868 (46 / 1,168 chunks · 3.9% of archive) |
| Verified multi-year findings | **7 / 10** (3 rejected by verifier for quote/ID mismatch) | 9 / 10 (7 of 10 span only 1 adjacent year) |
| Verbatim exact quotes verified | **19** | 19 |
| **Full-archive evidence coverage in 64K chunks** | **100% (7 / 7)** | **14.3% (1 / 7 · 6 of 7 absent from retrieved chunks)** |
| **Full-archive verified-finding recall** | **100% (7 / 7)** | **14.3% (1 / 7 matched · 6 missed)** |
| Wall-clock latency (single request) | **159.7 s** *(only +6.3 s for 26.3× more tokens)* | 153.4 s |

### Verified Multi-Year Disclosure Differences (`BA`, FY2019–FY2025)

All 7 verified findings below contain exact verbatim quotes verified against the
cleaned SEC filings with direct `sec.gov` archive links (full evidence and
word-level diffs in [`examples/boeing-ba/verification.json`](examples/boeing-ba/verification.json)
and [`docs/index.html`](docs/index.html)):

| ID | Category | Span | Verified Change | Present in 64K RAG Chunks? |
|---|---|---|---|---|
| `F01` | `target_revision` | 3 yr (`FY2022–FY2025`) | 737 production rate targets revised across FY2022, FY2023, and FY2025 10-Ks | No (`0/3` quotes) |
| `F03` | `target_revision` | 5 yr (`FY2020–FY2025`) | 787 production rate plan revised between FY2020 and FY2025 10-Ks | Partial (`1/2` quotes) |
| `F04` | `metric_definition_change` | 5 yr (`FY2020–FY2025`) | 737 accounting quantity reduced in FY2020 and raised by FY2025 | No (`0/2` quotes) |
| `F05` | `risk_language_change` | 3 yr (`FY2020–FY2023`) | Dedicated COVID-19 risk section first appears in FY2020, removed by FY2023 | No (`0/2` quotes) |
| `F06` | `risk_language_change` | 1 yr (`FY2024–FY2025`) | Spirit AeroSystems acquisition risk reworded after transaction closing | No (`0/2` quotes) |
| `F07` | `risk_language_change` | 3 yr (`FY2019–FY2022`) | Climate change risk factor added between FY2019 and FY2022 10-Ks | Yes (`2/2` quotes) |
| `F08` | `metric_definition_change` | 1 yr (`FY2022–FY2023`) | Reportable business segment count reduced from four to three | No (`0/2` quotes) |

*Note:* Three additional raw model findings (`F02` 777X delivery schedule, `F09`
proxy individual performance multiplier cap, `F10` 10-K vs proxy annual
incentive score) each had 1–2 exact quotes verified and 1 quote rejected by the
strict verifier (for example citing filing year vs. fiscal year ID), and are
excluded from the verified count above.

## How It Uses SubQ Savant

1. **SEC EDGAR Fetcher & iXBRL Cleaner (`edgar.py`):** Resolves any U.S. ticker
   via public SEC endpoints, strips hidden XBRL tags/CSS/boilerplate with
   `lxml`, preserves readable paragraphs and tables with stable `[Pxxxx]` IDs,
   and packs all filings chronologically without dropping years.
2. **Corpus-First Single-Request Prompt (`prompts.py`, `savant.py`):** Places
   the full 1.36M-token archive before the strict neutral JSON schema and
   zero-tool directive. Supports `--backend opencode` (free zero-key
   `opencode/subq-savant-1.4-free#low`), `--backend subq-api`
   (`https://api.subq.ai/v1` with `SUBQ_API_KEY`), and `--backend replay`
   (100% offline deterministic replay after the free window).
3. **Deterministic Verifier (`verify.py`):** Checks every cited `filing_id` and
   quote verbatim against the cleaned SEC text (`exact`, `normalized`,
   `substring_anchor`, or `missing`), attaches exact character offsets and
   canonical `https://www.sec.gov/Archives/edgar/data/...` URLs, and computes
   word-level diffs (`difflib.SequenceMatcher`) and year spans mechanically.
4. **Controlled 64K RAG Baseline (`baseline.py`) & Dashboard (`report.py`):**
   Evaluates 64K BM25 + TF-IDF retrieval through the same model, prompt, and
   verifier, and renders a zero-CDN interactive `FY2019–FY2025` matrix HTML
   report.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# Run offline tests (26 unit tests)
pytest -q

# Inspect committed offline Boeing dashboard (zero API cost)
open docs/index.html

# Run on any U.S. public company ticker
filing-drift fetch --ticker BA --years 7 --cache-dir data/edgar --out runs/BA/manifest.json
filing-drift pack --manifest runs/BA/manifest.json --target-tokens 2500000 --out-dir runs/BA
filing-drift audit --manifest runs/BA/manifest.json --out-dir runs/BA/audit --backend opencode --model opencode/subq-savant-1.4-free#low
filing-drift baseline --manifest runs/BA/manifest.json --out-dir runs/BA/audit --backend opencode --model opencode/subq-savant-1.4-free#low
filing-drift render --report runs/BA/audit/verification.json --manifest runs/BA/manifest.json --comparison runs/BA/audit/comparison.json --out runs/BA/report.html
```

Set `SEC_USER_AGENT` (or `--user-agent`) to your own contact string when
fetching from SEC EDGAR. A built-in freeze guard refuses accidental paid Savant
calls after `2026-12-13 20:00 UTC` unless `--allow-paid` is passed.

## Neutrality & Limitations

- All prompt instructions, labels, and dashboard text describe textual
  differences neutrally (`removed`, `reworded`, `first appears`, `revised
  target`, `added`). This tool never alleges intent, concealment, or
  wrongdoing, includes no company logos, implies no company endorsement, and is
  not investment advice.
- Exact string matching intentionally rejects paraphrased or slightly altered
  table quotes (`F02`, `F09`, `F10` in the example run) rather than accepting
  unverified text.
- Filing IDs use filing year (`BA-10K-2026` for FY2025 filed Jan 2026); fiscal
  year is tracked separately in `fiscal_year`.

## Credits & Licence

- Code: MIT License ([`LICENSE`](LICENSE)).
- Example filings: U.S. Securities and Exchange Commission EDGAR public archive
  (public domain, 17 U.S.C. § 105).
- Built for Subquadratic's Contextmaxxing Competition (`#BuiltWithSavant #contest`).
