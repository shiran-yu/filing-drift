"""SEC EDGAR acquisition, HTML/iXBRL cleaning, and multi-year packing.

Design notes
------------
* The HTTP client identifies itself with a configurable ``User-Agent`` and
  sleeps between uncached requests.  Responses are cached on disk so repeated
  runs are free and deterministic.
* Filings are cleaned with BeautifulSoup + lxml.  Inline XBRL header blocks,
  ``ix:hidden`` content, scripts, styles, hidden containers and layout noise are
  removed before paragraph extraction.
* ``pack_filings`` assigns stable paragraph ids, preserves chronological order,
  and -- when the clean corpus exceeds the target token budget -- keeps core
  narrative sections across every year instead of dropping whole filings.
* Cleaned per-filing text files are written next to the manifest.  The verifier
  searches those same files, so every citation is checked against the exact
  text that was packed.
"""

from __future__ import annotations

import dataclasses
import html as html_lib
import json
import os
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx
from bs4 import BeautifulSoup, Comment

from .savant import count_o200k_tokens

DEFAULT_USER_AGENT = (
    "filing-drift/0.1 (SEC EDGAR research tool; "
    "contact: filing-drift@example.com)"
)
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = (
    "https://www.sec.gov/Archives/edgar/data/{cik_int}/"
    "{accession_nodash}/{primary_document}"
)
POLITE_SLEEP_S = 0.25
DEFAULT_FORMS: tuple[str, ...] = ("10-K", "DEF 14A")

# A small offline fallback so common tickers work even when the SEC ticker map
# is unreachable.  CIKs are the zero-padding-free SEC company numbers.
TICKER_CIK_FALLBACK: dict[str, int] = {
    "BA": 12927,
    "INTC": 50863,
    "NVDA": 1045810,
    "AAPL": 320193,
    "MSFT": 789019,
    "META": 1326801,
    "TSLA": 1318605,
    "JPM": 19617,
}

FORM_SLUGS = {"10-K": "10K", "DEF 14A": "DEF14A"}
FORM_ORDER = {"10-K": 0, "DEF 14A": 1}

# Unicode punctuation that frequently differs between SEC HTML and model output.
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


def normalize_text(text: str) -> str:
    """Normalize whitespace, unicode punctuation and HTML entities."""

    if not text:
        return ""
    text = html_lib.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_PUNCT_TRANSLATION)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _compact_style(tag: Any) -> str:
    style = tag.get("style") if hasattr(tag, "get") else None
    return re.sub(r"\s+", "", str(style or "").lower())


def _hidden_css_classes(soup: BeautifulSoup) -> set[str]:
    """Collect simple ``.class { display:none }`` rules before styles vanish."""

    classes: set[str] = set()
    for style_tag in soup.find_all("style"):
        css = style_tag.get_text(" ", strip=True)
        for match in re.finditer(
            r"\.([A-Za-z0-9_-]+)\s*\{[^}]*?display\s*:\s*none",
            css,
            flags=re.I | re.S,
        ):
            classes.add(match.group(1))
    return classes


def _remove_noise(soup: BeautifulSoup) -> None:
    # CSS rules must be read before the <style> elements are decomposed.
    hidden_classes = _hidden_css_classes(soup)

    for tag in list(
        soup.find_all(
            ["script", "style", "noscript", "template", "svg", "iframe", "object", "embed"]
        )
    ):
        tag.decompose()

    # ix:header contains the XBRL document header; ix:hidden contains facts that
    # are not visible to a human reader.  Remove both, including nested copies.
    changed = True
    while changed:
        changed = False
        for tag in list(soup.find_all(True)):
            name = str(getattr(tag, "name", "") or "").lower()
            if name in {"ix:hidden", "ix:header"}:
                tag.decompose()
                changed = True

    for tag in list(soup.find_all(True)):
        style = _compact_style(tag)
        if "display:none" in style or "visibility:hidden" in style:
            tag.decompose()
            continue
        if tag.has_attr("hidden"):
            tag.decompose()
            continue
        if hidden_classes:
            tag_classes = set(tag.get("class", []) or [])
            if tag_classes & hidden_classes:
                tag.decompose()

    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()


def _is_noise_paragraph(text: str) -> bool:
    if len(text) < 3:
        return True
    if re.fullmatch(r"[\d\s.,:%$()\-/|]+", text):
        return True
    if text.lower() in {"page", "table of contents"}:
        return False
    return False


def _table_rows(table: Any) -> list[str]:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells: list[str] = []
        direct = tr.find_all(["td", "th"], recursive=False)
        if not direct:
            direct = tr.find_all(["td", "th"])
        for cell in direct:
            cell_text = normalize_text(cell.get_text(" ", strip=True))
            if cell_text:
                cells.append(cell_text)
        if not cells:
            continue
        row = " | ".join(cells)
        if _is_noise_paragraph(row):
            continue
        rows.append(row)
    return rows


def _inline_tables(soup: BeautifulSoup) -> None:
    """Replace each outer table with one paragraph per compact row, in place."""

    for table in list(soup.find_all("table")):
        if table.find_parent("table") is not None:
            continue
        rows = _table_rows(table)
        for row in rows:
            paragraph = soup.new_tag("p")
            paragraph.string = row
            table.insert_before(paragraph)
        table.decompose()


def _extract_blocks(body: Any) -> list[str]:
    block_names = [
        "p",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "dt",
        "dd",
        "caption",
        "pre",
        "address",
        "section",
        "article",
    ]
    block_set = set(block_names)
    paragraphs: list[str] = []

    for element in body.descendants:
        name = getattr(element, "name", None)
        if not name:
            continue
        name = str(name).lower()
        if name in block_set:
            # Process only leaf blocks: a container's text would duplicate the
            # paragraphs nested inside it.
            if element.find(block_names, recursive=True) is not None:
                continue
            text = normalize_text(element.get_text(" ", strip=True))
        elif name == "div":
            if element.find(block_names, recursive=True) is not None:
                continue
            if element.find("div", recursive=True) is not None:
                continue
            if element.find_parent(block_names) is not None:
                continue
            text = normalize_text(element.get_text(" ", strip=True))
        elif name in {"ix:nonnumeric", "ix:nonfraction"}:
            # Inline XBRL facts are usually inside a paragraph or layout div.
            # A bare fact at the top level still deserves to be read; one
            # nested in a block or div is already covered by its container.
            if element.find_parent(block_names + ["div"]) is not None:
                continue
            text = normalize_text(element.get_text(" ", strip=True))
        else:
            continue

        if not text or _is_noise_paragraph(text):
            continue
        if paragraphs and paragraphs[-1] == text:
            continue
        paragraphs.append(text)

    if not paragraphs:
        # Last-resort fallback for unusual documents with no block markup.
        for line in body.get_text("\n").splitlines():
            text = normalize_text(line)
            if text and not _is_noise_paragraph(text):
                if not paragraphs or paragraphs[-1] != text:
                    paragraphs.append(text)
    return paragraphs


def clean_filing_html(html: str) -> list[str]:
    """Clean an SEC HTML/iXBRL filing into readable, paragraph-indexed text.

    The returned list contains one clean paragraph or compact table row per
    element.  Hidden XBRL facts, scripts, styles, invisible containers and
    layout noise are omitted.  Whitespace and unicode punctuation are
    normalized so downstream verification is stable.
    """

    if not html or not str(html).strip():
        return []
    import warnings
    from bs4 import XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    try:
        soup = BeautifulSoup(str(html), "lxml")
    except Exception:
        soup = BeautifulSoup(str(html), "html.parser")

    _remove_noise(soup)
    _inline_tables(soup)
    body = soup.body or soup
    return _extract_blocks(body)


def _fiscal_year_10k(report_date: str, filing_date: str) -> int:
    if report_date and re.match(r"\d{4}", report_date):
        return int(report_date[:4])
    year = int(filing_date[:4]) if re.match(r"\d{4}", filing_date) else 0
    if filing_date and int(filing_date[5:7] or 0) <= 6:
        return year - 1 if year else 0
    return year


def _fiscal_year_proxy(report_date: str, filing_date: str) -> int:
    """Approximate the fiscal year a proxy statement reports on.

    Most proxies are filed in the first half of the calendar year for the prior
    fiscal year; companies with summer/autumn fiscal year ends file later.  The
    heuristic keeps proxy evidence aligned with the matching 10-K in the common
    case while remaining transparent in the manifest.
    """

    anchor = report_date or filing_date
    if not anchor or not re.match(r"\d{4}", anchor):
        return 0
    year = int(anchor[:4])
    month = int(anchor[5:7] or 0) if len(anchor) >= 7 else 0
    return year - 1 if 0 < month <= 6 else year


def _accession_nodash(accession: str) -> str:
    return str(accession).replace("-", "").strip()


def canonical_archive_url(cik: str | int, accession: str, primary_document: str) -> str:
    return ARCHIVE_URL.format(
        cik_int=int(cik),
        accession_nodash=_accession_nodash(accession),
        primary_document=str(primary_document).lstrip("/"),
    )


@dataclass
class Filing:
    """A single SEC filing and its cleaned paragraphs."""

    filing_id: str
    form: str
    filing_date: str
    fiscal_year: int
    accession: str
    url: str
    ticker: str = ""
    cik: str = ""
    company: str = ""
    filing_year: int = 0
    primary_document: str = ""
    paragraphs: list[str] = field(default_factory=list)
    text_file: str = ""
    packed: bool = True
    tokens: int = 0
    selected_tokens: int = 0
    selected_paragraph_count: int = 0
    selected_para_ids: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)

    @property
    def paragraph_count(self) -> int:
        return len(self.paragraphs)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "filing_id": self.filing_id,
            "form": self.form,
            "filing_date": self.filing_date,
            "fiscal_year": self.fiscal_year,
            "accession": self.accession,
            "url": self.url,
            "ticker": self.ticker,
            "cik": self.cik,
            "company": self.company,
            "filing_year": self.filing_year,
            "primary_document": self.primary_document,
            "text_file": self.text_file,
            "paragraph_count": self.paragraph_count,
            "packed": self.packed,
            "tokens": self.tokens,
            "selected_tokens": self.selected_tokens,
            "selected_paragraph_count": self.selected_paragraph_count,
            "selected_para_ids": list(self.selected_para_ids),
        }
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Filing":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class FilingArchive:
    company: str
    ticker: str
    cik: str
    filings: list[Filing] = field(default_factory=list)
    fetched_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    user_agent: str = ""

    def to_manifest(self, target_tokens: int = 2_700_000) -> "FilingManifest":
        total = sum(count_o200k_tokens(f.text) for f in self.filings)
        return FilingManifest(
            company=self.company,
            ticker=self.ticker,
            cik=self.cik,
            generated_utc=self.fetched_utc,
            target_tokens=target_tokens,
            total_tokens=total,
            packed_tokens=0,
            truncated=False,
            years_covered=sorted({f.fiscal_year for f in self.filings if f.fiscal_year}),
            filings=self.filings,
        )


@dataclass
class FilingManifest:
    """Serializable inventory of all filings and their cleaned text files."""

    company: str = ""
    ticker: str = ""
    cik: str = ""
    generated_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    target_tokens: int = 2_700_000
    total_tokens: int = 0
    packed_tokens: int = 0
    truncated: bool = False
    years_covered: list[int] = field(default_factory=list)
    packed_corpus_path: str = ""
    schema_version: int = 1
    filings: list[Filing] = field(default_factory=list)
    base_dir: str = field(default="", repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "company": self.company,
            "ticker": self.ticker,
            "cik": self.cik,
            "generated_utc": self.generated_utc,
            "target_tokens": self.target_tokens,
            "total_tokens": self.total_tokens,
            "packed_tokens": self.packed_tokens,
            "truncated": self.truncated,
            "years_covered": list(self.years_covered),
            "packed_corpus_path": self.packed_corpus_path,
            "filings": [f.to_dict() for f in self.filings],
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.base_dir = str(path.parent)
        for filing in self.filings:
            if not filing.text_file:
                filing.text_file = f"{filing.filing_id}.txt"
            text_path = path.parent / filing.text_file
            text_path.parent.mkdir(parents=True, exist_ok=True)
            text_path.write_text(filing.text, encoding="utf-8")
            if not filing.tokens:
                filing.tokens = count_o200k_tokens(filing.text)
        self.total_tokens = sum(f.tokens for f in self.filings)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path, *, load_text: bool = True) -> "FilingManifest":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_filings = data.pop("filings", [])
        known = {f.name for f in dataclasses.fields(cls)}
        manifest = cls(
            **{k: v for k, v in data.items() if k in known},
            filings=[Filing.from_dict(item) for item in raw_filings],
        )
        manifest.base_dir = str(path.parent)
        if load_text:
            for filing in manifest.filings:
                if not filing.text_file:
                    filing.text_file = f"{filing.filing_id}.txt"
                text_path = path.parent / filing.text_file
                if not text_path.exists():
                    raise FileNotFoundError(
                        f"Cleaned text file missing for {filing.filing_id}: {text_path}"
                    )
                filing.paragraphs = text_path.read_text(
                    encoding="utf-8"
                ).splitlines()
        return manifest

    def resolve_path(self, relative: str | Path) -> Path:
        path = Path(relative)
        if path.is_absolute():
            return path
        return Path(self.base_dir or ".") / path


def select_filings_from_submissions(
    submissions: dict[str, Any],
    ticker: str,
    *,
    years: int = 7,
    forms: Sequence[str] = DEFAULT_FORMS,
) -> list[Filing]:
    """Select the most recent annual reports and proxy statements.

    Pure function (no network) so the EDGAR selection logic is unit-testable.
    """

    ticker = ticker.upper().strip()
    company = str(submissions.get("name", "") or "")
    cik = str(submissions.get("cik", "") or "").strip()
    recent = (submissions.get("filings") or {}).get("recent") or {}
    if not recent or not recent.get("form"):
        return []

    columns = {key: value for key, value in recent.items() if isinstance(value, list)}
    n = max((len(values) for values in columns.values()), default=0)
    records: list[dict[str, Any]] = []
    for idx in range(n):
        record = {
            key: (values[idx] if idx < len(values) else "")
            for key, values in columns.items()
        }
        records.append(record)

    requested_forms = {str(form) for form in forms}
    selected: list[Filing] = []
    for form in requested_forms:
        candidates = [
            record
            for record in records
            if str(record.get("form", "")).strip() == form
            and str(record.get("primaryDocument", "")).strip()
        ]
        candidates.sort(key=lambda r: str(r.get("filingDate", "")), reverse=True)
        for record in candidates[: max(0, int(years))]:
            accession = str(record.get("accessionNumber", "")).strip()
            filing_date = str(record.get("filingDate", "")).strip()
            report_date = str(record.get("reportDate", "") or "").strip()
            primary_document = str(record.get("primaryDocument", "")).strip()
            if not accession or not filing_date or not primary_document:
                continue
            filing_year = int(filing_date[:4]) if filing_date[:4].isdigit() else 0
            fiscal_year = (
                _fiscal_year_10k(report_date, filing_date)
                if form == "10-K"
                else _fiscal_year_proxy(report_date, filing_date)
            )
            selected.append(
                Filing(
                    filing_id="",  # assigned below to keep ids unique
                    form=form,
                    filing_date=filing_date,
                    fiscal_year=fiscal_year,
                    accession=accession,
                    url=canonical_archive_url(cik or "0", accession, primary_document),
                    ticker=ticker,
                    cik=cik,
                    company=company,
                    filing_year=filing_year,
                    primary_document=primary_document,
                )
            )

    selected.sort(
        key=lambda f: (
            f.filing_date,
            FORM_ORDER.get(f.form, 9),
            f.accession,
        )
    )

    slug_counts: Counter[str] = Counter()
    for filing in selected:
        slug = FORM_SLUGS.get(filing.form, re.sub(r"[^A-Za-z0-9]", "", filing.form))
        base = f"{ticker}-{slug}-{filing.filing_year or filing.fiscal_year}"
        slug_counts[base] += 1
        filing.filing_id = (
            base if slug_counts[base] == 1 else f"{base}-{slug_counts[base]}"
        )
    return selected


class EDGARClient:
    """Small, polite, caching SEC EDGAR client."""

    def __init__(
        self,
        cache_dir: str | Path = "data/edgar",
        *,
        user_agent: str | None = None,
        sleep_s: float = POLITE_SLEEP_S,
        timeout_s: float = 60.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.user_agent = (
            user_agent
            or os.environ.get("SEC_USER_AGENT")
            or DEFAULT_USER_AGENT
        ).strip()
        self.sleep_s = max(0.0, float(sleep_s))
        self.timeout_s = float(timeout_s)
        self._client = httpx.Client(
            headers={
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
            },
            timeout=self.timeout_s,
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "EDGARClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _get_text(self, url: str, cache_path: Path | None = None) -> str:
        if cache_path is not None and cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="replace")

        if self.sleep_s:
            time.sleep(self.sleep_s)

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self._client.get(url)
                if response.status_code in {429, 500, 502, 503, 504}:
                    last_error = httpx.HTTPStatusError(
                        f"HTTP {response.status_code} for {url}",
                        request=response.request,
                        response=response,
                    )
                    time.sleep(2.0 * (attempt + 1))
                    continue
                response.raise_for_status()
                text = response.text
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(text, encoding="utf-8")
                return text
            except httpx.HTTPError as exc:  # network / status errors
                last_error = exc
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"SEC request failed after retries: {url}: {last_error}")

    def _get_json(self, url: str, cache_path: Path) -> Any:
        return json.loads(self._get_text(url, cache_path))

    def resolve_cik(self, ticker: str) -> int:
        """Resolve a ticker to its SEC CIK, preferring the offline fallback."""

        key = ticker.upper().strip()
        if key in TICKER_CIK_FALLBACK:
            return TICKER_CIK_FALLBACK[key]

        cache_path = self.cache_dir / "company_tickers.json"
        try:
            data = self._get_json(COMPANY_TICKERS_URL, cache_path)
        except Exception as exc:
            raise KeyError(
                f"Ticker {ticker!r} is not in the built-in fallback map and the "
                f"SEC company_tickers.json lookup failed: {exc}"
            ) from exc
        for item in data.values():
            if str(item.get("ticker", "")).upper() == key:
                return int(item["cik_str"])
        raise KeyError(f"Unknown SEC ticker: {ticker!r}")

    def lookup_ticker(self, ticker: str) -> dict[str, Any]:
        key = ticker.upper().strip()
        cik = self.resolve_cik(key)
        company = ""
        cache_path = self.cache_dir / "company_tickers.json"
        if cache_path.exists():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                for item in data.values():
                    if int(item.get("cik_str", -1)) == cik:
                        company = str(item.get("title", "") or "")
                        break
            except Exception:
                company = ""
        return {"ticker": key, "cik": str(cik), "company": company}

    def get_submissions(self, cik: str | int) -> dict[str, Any]:
        cik_int = int(cik)
        url = SUBMISSIONS_URL.format(cik=cik_int)
        cache_path = self.cache_dir / "submissions" / f"CIK{cik_int:010d}.json"
        return self._get_json(url, cache_path)

    def fetch_filing_html(self, filing: Filing) -> str:
        accession = _accession_nodash(filing.accession)
        cache_path = (
            self.cache_dir
            / "filings"
            / accession
            / str(filing.primary_document).lstrip("/")
        )
        return self._get_text(filing.url, cache_path)

    def fetch_archive(
        self,
        ticker: str,
        *,
        years: int = 7,
        forms: Sequence[str] = DEFAULT_FORMS,
    ) -> FilingArchive:
        cik = self.resolve_cik(ticker)
        submissions = self.get_submissions(cik)
        company = str(submissions.get("name", "") or "")
        filings = select_filings_from_submissions(
            submissions, ticker, years=years, forms=forms
        )
        if not filings:
            raise RuntimeError(
                f"No {list(forms)} filings found for {ticker.upper()} "
                f"(CIK {cik})."
            )
        for filing in filings:
            filing.cik = str(cik)
            filing.company = company
            filing.paragraphs = clean_filing_html(self.fetch_filing_html(filing))
            filing.tokens = count_o200k_tokens(filing.text)
        return FilingArchive(
            company=company,
            ticker=ticker.upper(),
            cik=str(cik),
            filings=filings,
            user_agent=self.user_agent,
        )


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

_BLOCK_SECTION_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\bitem\s*1a\b|\brisk\s+factors?\b", re.I), 3),
    (
        re.compile(
            r"\bitem\s*7\b|\bmanagement'?s\s+discussion\b|\bmd&a\b",
            re.I,
        ),
        3,
    ),
    (
        re.compile(
            r"\bcompensation\s+discussion\b|\bexecutive\s+compensation\b|"
            r"\bcd&a\b|\bsummary\s+compensation\b",
            re.I,
        ),
        3,
    ),
    (re.compile(r"\bitem\s*3\b|\blegal\s+proceedings?\b", re.I), 2),
    (re.compile(r"\bcontingenc|\bcommitments\s+and\s+contingenc", re.I), 2),
    (re.compile(r"\bitem\s*1\b|\bbusiness\b", re.I), 2),
    (
        re.compile(
            r"\bitem\s*8\b|\bfinancial\s+statements?\b|"
            r"\bnotes\s+to\s+(the\s+)?consolidated\b",
            re.I,
        ),
        2,
    ),
    (re.compile(r"\bitem\s*7a\b|\bquantitative\s+and\s+qualitative\b", re.I), 2),
    (re.compile(r"\bitem\s*2\b|\bproperties\b", re.I), 1),
)


def _detect_section(text: str) -> int | None:
    stripped = text.strip()
    for pattern, score in _BLOCK_SECTION_PATTERNS:
        if pattern.search(stripped):
            return score
    return None


def _section_scores(paragraphs: Sequence[str], form: str) -> list[int]:
    current = 2 if form == "DEF 14A" else 1
    scores: list[int] = []
    for text in paragraphs:
        detected = _detect_section(text)
        if detected is not None:
            short_heading = len(text) <= 180
            heading_prefix = text.lower().lstrip().startswith(
                (
                    "item",
                    "note",
                    "part",
                    "compensation discussion",
                    "executive compensation",
                    "risk factors",
                    "management",
                )
            )
            if short_heading or heading_prefix:
                current = detected
        scores.append(current)
    return scores


@dataclass
class _ParagraphRecord:
    filing_index: int
    para_index: int
    para_id: str
    text: str
    tokens: int
    score: int


@dataclass
class PackResult:
    packed_text: str
    manifest: FilingManifest
    manifest_path: Path | None = None
    packed_text_path: Path | None = None
    selected: dict[str, list[tuple[str, str]]] = field(default_factory=dict)


def _select_with_budget(
    records_by_filing: list[list[_ParagraphRecord]],
    target_tokens: int,
) -> tuple[dict[int, set[int]], int, bool]:
    total_tokens = sum(
        record.tokens for records in records_by_filing for record in records
    )
    selected: dict[int, set[int]] = {
        idx: set() for idx in range(len(records_by_filing))
    }
    if total_tokens <= target_tokens:
        for idx, records in enumerate(records_by_filing):
            selected[idx] = {record.para_index for record in records}
        return selected, total_tokens, False

    used = 0
    # Score 3 first (risk factors, MD&A, CD&A), then 2, then 1.  Within each
    # score band we take one paragraph per filing in turn, so a cut never
    # removes an entire year's core narrative.
    for score in (3, 2, 1, 0):
        queues = [
            [record for record in records if record.score == score]
            for records in records_by_filing
        ]
        pointers = [0] * len(queues)
        while True:
            progressed = False
            for filing_idx, queue in enumerate(queues):
                pointer = pointers[filing_idx]
                while pointer < len(queue):
                    record = queue[pointer]
                    pointer += 1
                    if used + record.tokens <= target_tokens or used == 0:
                        selected[filing_idx].add(record.para_index)
                        used += record.tokens
                        progressed = True
                        break
                pointers[filing_idx] = pointer
            if not progressed or used >= target_tokens:
                break

    # Guarantee at least one paragraph per filing when the budget allows it.
    for filing_idx, records in enumerate(records_by_filing):
        if records and not selected[filing_idx]:
            chosen = min(records, key=lambda r: (r.tokens, r.para_index))
            selected[filing_idx].add(chosen.para_index)
            used += chosen.tokens

    # If the minimum-coverage rule overshot the budget, drop the least valuable
    # paragraph from a filing that still has more than one selected.
    while used > target_tokens:
        candidates: list[tuple[int, int, int, _ParagraphRecord]] = []
        for filing_idx, records in enumerate(records_by_filing):
            if len(selected[filing_idx]) <= 1:
                continue
            for record in records:
                if record.para_index in selected[filing_idx]:
                    candidates.append(
                        (record.score, -record.tokens, filing_idx, record)
                    )
        if not candidates:
            break
        _, _, filing_idx, record = min(candidates, key=lambda item: item[:3])
        selected[filing_idx].discard(record.para_index)
        used -= record.tokens

    return selected, used, True


def pack_filings(
    filings: Iterable[Filing],
    target_tokens: int = 2_700_000,
    *,
    company: str = "",
    ticker: str = "",
    cik: str = "",
    out_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    packed_text_path: str | Path | None = None,
) -> PackResult:
    """Pack all filings into one chronological, paragraph-indexed archive.

    If the clean corpus exceeds ``target_tokens``, paragraphs are selected by
    section priority in a round-robin across filings, preserving core narrative
    sections (risk factors, legal proceedings, MD&A, contingencies, proxy CD&A
    / executive compensation) in every year.
    """

    ordered = sorted(
        list(filings),
        key=lambda f: (
            f.filing_date or "",
            FORM_ORDER.get(f.form, 9),
            f.filing_id,
        ),
    )
    if not ordered:
        raise ValueError("No filings supplied to pack_filings().")

    company = company or ordered[0].company or ""
    ticker = (ticker or ordered[0].ticker or "").upper()
    cik = cik or ordered[0].cik or ""
    target_tokens = int(target_tokens)

    records_by_filing: list[list[_ParagraphRecord]] = []
    for filing_idx, filing in enumerate(ordered):
        scores = _section_scores(filing.paragraphs, filing.form)
        records: list[_ParagraphRecord] = []
        for para_index, text in enumerate(filing.paragraphs):
            records.append(
                _ParagraphRecord(
                    filing_index=filing_idx,
                    para_index=para_index,
                    para_id=f"P{para_index + 1:04d}",
                    text=text,
                    tokens=count_o200k_tokens(text),
                    score=scores[para_index],
                )
            )
        records_by_filing.append(records)

    selected, selected_tokens, truncated = _select_with_budget(
        records_by_filing, target_tokens
    )

    lines: list[str] = [
        f'<disclosure_archive company="{html_lib.escape(company, quote=True)}" '
        f'ticker="{html_lib.escape(ticker, quote=True)}" '
        f'cik="{html_lib.escape(str(cik), quote=True)}">'
    ]
    selected_by_filing: dict[str, list[tuple[str, str]]] = {}

    for filing_idx, filing in enumerate(ordered):
        chosen = [
            record
            for record in records_by_filing[filing_idx]
            if record.para_index in selected[filing_idx]
        ]
        chosen.sort(key=lambda record: record.para_index)
        selected_by_filing[filing.filing_id] = [
            (record.para_id, record.text) for record in chosen
        ]
        filing.selected_paragraph_count = len(chosen)
        filing.selected_para_ids = [record.para_id for record in chosen]
        filing.selected_tokens = sum(record.tokens for record in chosen)
        filing.packed = bool(chosen)
        if not filing.tokens:
            filing.tokens = sum(
                record.tokens for record in records_by_filing[filing_idx]
            )

        lines.append(
            f'<filing id="{html_lib.escape(filing.filing_id, quote=True)}" '
            f'form="{html_lib.escape(filing.form, quote=True)}" '
            f'filing_date="{html_lib.escape(filing.filing_date, quote=True)}" '
            f'fiscal_year="{filing.fiscal_year}" '
            f'accession="{html_lib.escape(filing.accession, quote=True)}" '
            f'url="{html_lib.escape(filing.url, quote=True)}">'
        )
        for record in chosen:
            lines.append(f"[{record.para_id}] {record.text}")
        lines.append("</filing>")

    lines.append("</disclosure_archive>")
    packed_text = "\n".join(lines)

    manifest = FilingManifest(
        company=company,
        ticker=ticker,
        cik=str(cik),
        generated_utc=datetime.now(timezone.utc).isoformat(),
        target_tokens=target_tokens,
        total_tokens=sum(
            record.tokens for records in records_by_filing for record in records
        ),
        packed_tokens=count_o200k_tokens(packed_text),
        truncated=truncated
        or any(
            filing.selected_paragraph_count < filing.paragraph_count
            for filing in ordered
        ),
        years_covered=sorted(
            {filing.fiscal_year for filing in ordered if filing.fiscal_year}
        ),
        filings=ordered,
    )

    resolved_manifest_path = Path(manifest_path) if manifest_path else None
    resolved_packed_path = Path(packed_text_path) if packed_text_path else None
    if out_dir is not None:
        out_dir = Path(out_dir)
        if resolved_manifest_path is None:
            resolved_manifest_path = out_dir / "manifest.json"
        if resolved_packed_path is None:
            resolved_packed_path = out_dir / "packed_corpus.txt"
    if resolved_manifest_path is not None and resolved_packed_path is None:
        resolved_packed_path = resolved_manifest_path.parent / "packed_corpus.txt"

    if resolved_packed_path is not None:
        resolved_packed_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_packed_path.write_text(packed_text, encoding="utf-8")
        if resolved_manifest_path is not None:
            try:
                manifest.packed_corpus_path = str(
                    resolved_packed_path.relative_to(resolved_manifest_path.parent)
                )
            except ValueError:
                manifest.packed_corpus_path = str(resolved_packed_path)
        else:
            manifest.packed_corpus_path = str(resolved_packed_path)

    if resolved_manifest_path is not None:
        manifest.save(resolved_manifest_path)

    return PackResult(
        packed_text=packed_text,
        manifest=manifest,
        manifest_path=resolved_manifest_path,
        packed_text_path=resolved_packed_path,
        selected=selected_by_filing,
    )


__all__ = [
    "DEFAULT_FORMS",
    "DEFAULT_USER_AGENT",
    "EDGARClient",
    "Filing",
    "FilingArchive",
    "FilingManifest",
    "PackResult",
    "TICKER_CIK_FALLBACK",
    "canonical_archive_url",
    "clean_filing_html",
    "normalize_text",
    "pack_filings",
    "select_filings_from_submissions",
]
