"""Dual-backend client for SubQ Savant 1.4 (OpenCode free, SubQ API, offline replay).

This is a standalone adaptation of the reference client used by the
``filing-drift`` package.  It supports:

* ``opencode`` -- zero-key free execution through
  ``opencode run -m opencode/subq-savant-1.4-free`` with the prompt piped on
  stdin as ONE request and zero tool calls.
* ``subq-api`` -- the OpenAI-compatible SubQ endpoint
  (``https://api.subq.ai/v1``) when ``SUBQ_API_KEY`` is set.
* ``replay`` -- deterministic offline replay from a saved response JSON, so
  the repository keeps working after the free window closes.
* a freeze guard that refuses accidental paid Savant calls after the free
  window unless the caller explicitly passes ``allow_paid=True``.
* tolerant JSON extraction from model output (plain JSON, fenced JSON, or a
  JSON object embedded in prose).

No module outside ``filing_drift`` is imported.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tiktoken

DEFAULT_OPENCODE_BIN = os.path.expanduser("~/.opencode/bin/opencode")
DEFAULT_OPENCODE_MODEL = "opencode/subq-savant-1.4-free"
DEFAULT_SUBQ_MODEL = "subq-savant-1.4"
DEFAULT_SUBQ_BASE_URL = "https://api.subq.ai/v1"
FREEZE_UTC = datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)

_ENCODER: Any | None = None
_ENCODER_FAILED = False


@dataclass
class SavantResponse:
    """A single Savant request and its measured response metadata."""

    backend: str
    model: str
    prompt_sha256: str
    prompt_chars: int
    prompt_o200k_tokens: int
    elapsed_s: float
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    finish_reason: str | None = None
    tool_calls_count: int = 0
    cost_usd: float = 0.0
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> "SavantResponse":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def _get_encoder() -> Any | None:
    """Return a cached o200k encoder, or ``None`` when unavailable offline."""

    global _ENCODER, _ENCODER_FAILED
    if _ENCODER is not None or _ENCODER_FAILED:
        return _ENCODER
    try:
        _ENCODER = tiktoken.get_encoding("o200k_base")
    except Exception:  # pragma: no cover - only hit on offline, uncached tiktoken
        _ENCODER_FAILED = True
        _ENCODER = None
    return _ENCODER


def count_o200k_tokens(text: str) -> int:
    """Count o200k_base tokens, with a conservative character fallback.

    The fallback keeps the package usable in a fully offline environment where
    tiktoken has not cached its vocabulary.  With the vocabulary available the
    result is exact.
    """

    if not text:
        return 0
    enc = _get_encoder()
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text, disallowed_special=()))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_json_payload(text: str) -> Any:
    """Extract a JSON object or array from model output, tolerating fences."""

    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Empty model output; cannot parse JSON.")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", cleaned, flags=re.S | re.I)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for start_char in ("{", "["):
        idx = cleaned.find(start_char)
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                return obj
            except json.JSONDecodeError:
                idx = cleaned.find(start_char, idx + 1)

    raise ValueError(
        f"Could not extract valid JSON from output (len={len(cleaned)}): "
        f"{cleaned[:300]!r}"
    )


def _check_freeze_guard(backend: str, model: str, allow_paid: bool) -> None:
    if allow_paid or backend == "replay":
        return
    if "savant" not in (model or "").lower():
        return
    now = datetime.now(timezone.utc)
    # Allow an explicit override for forks that intentionally run after the
    # free window.  The default remains the safe behaviour.
    freeze = FREEZE_UTC
    override = os.environ.get("SAVANT_FREEZE_UTC")
    if override:
        try:
            freeze = datetime.fromisoformat(override.replace("Z", "+00:00"))
            if freeze.tzinfo is None:
                freeze = freeze.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    if now >= freeze:
        raise RuntimeError(
            f"Savant free-window freeze guard tripped (now={now.isoformat()} >= "
            f"{freeze.isoformat()}). Use backend='replay' or pass "
            f"allow_paid=True explicitly."
        )


def call_savant(
    prompt: str,
    *,
    backend: str = "opencode",
    model: str | None = None,
    replay_path: Path | str | None = None,
    timeout_s: int = 900,
    max_tokens: int = 32_768,
    max_retries: int = 2,
    allow_paid: bool = False,
    opencode_bin: str = DEFAULT_OPENCODE_BIN,
    meta: dict[str, Any] | None = None,
) -> SavantResponse:
    """Send a single-request prompt to SubQ Savant, or replay a saved one."""

    prompt_hash = sha256_text(prompt)
    prompt_o200k = count_o200k_tokens(prompt)

    if backend == "replay":
        if replay_path is None:
            raise FileNotFoundError("Replay backend requires replay_path.")
        replay_path = Path(replay_path)
        if not replay_path.exists():
            raise FileNotFoundError(f"Replay file not found: {replay_path}")
        return SavantResponse.load(replay_path)

    if backend == "opencode":
        resolved_model = model or DEFAULT_OPENCODE_MODEL
        _check_freeze_guard(backend, resolved_model, allow_paid)
        return _call_opencode(
            prompt=prompt,
            prompt_hash=prompt_hash,
            prompt_o200k=prompt_o200k,
            model=resolved_model,
            timeout_s=timeout_s,
            max_retries=max_retries,
            opencode_bin=opencode_bin,
            meta=meta or {},
        )

    if backend == "subq-api":
        resolved_model = model or DEFAULT_SUBQ_MODEL
        _check_freeze_guard(backend, resolved_model, allow_paid)
        return _call_subq_api(
            prompt=prompt,
            prompt_hash=prompt_hash,
            prompt_o200k=prompt_o200k,
            model=resolved_model,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            meta=meta or {},
        )

    raise ValueError(
        f"Unknown backend: {backend!r} "
        "(expected 'opencode', 'subq-api', or 'replay')"
    )


def _call_opencode(
    *,
    prompt: str,
    prompt_hash: str,
    prompt_o200k: int,
    model: str,
    timeout_s: int,
    max_retries: int,
    opencode_bin: str,
    meta: dict[str, Any],
) -> SavantResponse:
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        with tempfile.TemporaryDirectory(prefix="filing_drift_oc_") as tmp_dir:
            cmd = [
                opencode_bin,
                "run",
                "-m",
                model,
                "--format",
                "json",
                "--archived",
            ]
            t0 = time.monotonic()
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                cwd=tmp_dir,
            )
            elapsed_s = time.monotonic() - t0

        if proc.returncode != 0:
            last_err = RuntimeError(
                f"opencode exited {proc.returncode} (attempt {attempt + 1}): "
                f"{proc.stderr[-800:]}"
            )
            if attempt < max_retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise last_err

        texts: list[str] = []
        tokens_info: dict[str, Any] = {}
        finish_reason: str | None = None
        tool_calls = 0
        cost = 0.0
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = ev.get("type")
            part = ev.get("part", {})
            if etype == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif etype == "step_finish":
                tokens_info = part.get("tokens", {}) or {}
                finish_reason = part.get("reason")
                cost += float(part.get("cost", 0.0) or 0.0)
            elif etype and "tool" in str(etype):
                tool_calls += 1

        answer_text = "".join(texts).strip()
        if not answer_text:
            last_err = RuntimeError(
                f"opencode returned empty text (attempt {attempt + 1}, "
                f"finish={finish_reason}): stderr={proc.stderr[-500:]}"
            )
            if attempt < max_retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise last_err

        cache = tokens_info.get("cache", {}) or {}
        return SavantResponse(
            backend="opencode",
            model=model,
            prompt_sha256=prompt_hash,
            prompt_chars=len(prompt),
            prompt_o200k_tokens=prompt_o200k,
            elapsed_s=round(elapsed_s, 2),
            text=answer_text,
            input_tokens=int(tokens_info.get("input", 0) or 0),
            output_tokens=int(tokens_info.get("output", 0) or 0),
            reasoning_tokens=int(tokens_info.get("reasoning", 0) or 0),
            cache_read_tokens=int(cache.get("read", 0) or 0),
            cache_write_tokens=int(cache.get("write", 0) or 0),
            finish_reason=finish_reason,
            tool_calls_count=tool_calls,
            cost_usd=cost,
            meta=meta,
        )

    assert last_err is not None
    raise last_err


def _call_subq_api(
    *,
    prompt: str,
    prompt_hash: str,
    prompt_o200k: int,
    model: str,
    timeout_s: int,
    max_tokens: int,
    meta: dict[str, Any],
) -> SavantResponse:
    from openai import OpenAI

    api_key = os.environ.get("SUBQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "SUBQ_API_KEY is not set. Export SUBQ_API_KEY or use "
            "backend='opencode' / backend='replay'."
        )
    base_url = os.environ.get("SUBQ_BASE_URL", DEFAULT_SUBQ_BASE_URL)
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)
    t0 = time.monotonic()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    elapsed_s = time.monotonic() - t0
    choice = resp.choices[0]
    text = (choice.message.content or "").strip()
    usage = resp.usage
    input_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    comp_details = getattr(usage, "completion_tokens_details", None)
    reasoning_tok = int(getattr(comp_details, "reasoning_tokens", 0) or 0)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    cache_read = int(getattr(prompt_details, "cached_tokens", 0) or 0)

    return SavantResponse(
        backend="subq-api",
        model=model,
        prompt_sha256=prompt_hash,
        prompt_chars=len(prompt),
        prompt_o200k_tokens=prompt_o200k,
        elapsed_s=round(elapsed_s, 2),
        text=text,
        input_tokens=input_tok,
        output_tokens=output_tok,
        reasoning_tokens=reasoning_tok,
        cache_read_tokens=cache_read,
        cache_write_tokens=0,
        finish_reason=choice.finish_reason,
        tool_calls_count=0,
        cost_usd=0.0,
        meta=meta,
    )
