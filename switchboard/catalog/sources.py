"""Catalog sources. Poll public endpoints, cross-check, never trust one.

OpenRouter and Vercel are UNAUTHENTICATED and carry real per-token prices, which
is why P0 produces a useful artifact with zero credentials and zero key
management. Anthropic's adds a genuine capabilities object; OpenAI's carries
almost nothing (five fields, none describing capability).

Every parser here was written against the LIVE payloads on 2026-08-21, not
against documentation. The plan is explicit that Anthropic's DOCUMENTED example
response shows max_input_tokens: 0 for claude-opus-5 -- a doc placeholder. Seed
from the live endpoint, never from the docs.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any

import httpx

from switchboard.config import CATALOG_ENDPOINTS

TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)


@dataclass
class RawCatalog:
    source: str
    http_status: int
    payload: Any
    fetched_at: datetime

    @property
    def sha(self) -> str:
        blob = json.dumps(self.payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class ParsedEndpoint:
    """One (model, provider, endpoint, quantization) row, source-normalized.

    `source` is carried through to the price row: two-source agreement is what
    gates a price into routing effect, and it cannot be computed after the
    provenance has been averaged away.
    """

    source: str
    provider_slug: str
    provider_model_id: str
    model_slug: str
    family: str
    api_path: str = "/v1/chat/completions"
    wire: str = "openai_chat"
    lane: str = "normalized"
    quantization: str = "unknown"
    ctx_in: int = 8192
    max_out: int | None = None
    caps: dict[str, bool] = field(default_factory=dict)
    supported_params: list[str] = field(default_factory=list)
    zdr: bool = False
    no_training: bool = False
    usd_in: Decimal | None = None
    usd_out: Decimal | None = None
    usd_cache_read: Decimal | None = None
    usd_cache_write: Decimal | None = None
    usd_reasoning: Decimal | None = None
    overrides: list[dict] = field(default_factory=list)
    expires_at: date | None = None
    open_weights: bool = False
    knowledge_cutoff: date | None = None
    released_at: date | None = None
    cot: str = "none"

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.provider_slug, self.provider_model_id, self.api_path, self.quantization)


# --- fetching ----------------------------------------------------------------


def fetch(source: str, *, headers: dict[str, str] | None = None) -> RawCatalog:
    url = CATALOG_ENDPOINTS[source]
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as c:
        r = c.get(url, headers=headers or {})
        try:
            payload = r.json()
        except ValueError:
            payload = {"_raw": r.text[:10_000]}
    return RawCatalog(source, r.status_code, payload, datetime.now(timezone.utc))


def fetch_all(include_authenticated: bool = True) -> list[RawCatalog]:
    """The two unauthenticated sources always; the first-party ones only when a
    key exists. A missing key is not an error -- it narrows the catalog, and the
    result reports which sources actually answered."""
    out = [fetch("openrouter"), fetch("vercel")]

    if include_authenticated and os.environ.get("ANTHROPIC_API_KEY"):
        out.append(fetch("anthropic", headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
        }))
    if include_authenticated and os.environ.get("OPENAI_API_KEY"):
        out.append(fetch("openai", headers={
            "authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        }))
    return out


# --- parsing -----------------------------------------------------------------


def _dec(v: Any) -> Decimal | None:
    if v is None or v == "":
        return None
    try:
        return Decimal(str(v))
    except (ValueError, ArithmeticError):
        return None


def _family_of(model_id: str) -> str:
    """Family is the shrinkage target, so it has to be stable across providers:
    the same weights served by Groq and Together must shrink toward one prior."""
    slug = model_id.split("/")[-1].lower()
    for fam in ("claude", "gpt", "gemini", "grok", "deepseek", "qwen", "llama",
                "mistral", "muse", "mythos", "fable", "command", "phi", "gpt-oss"):
        if fam in slug:
            return fam
    return slug.split("-")[0] or "unknown"


_OPEN_WEIGHT_FAMILIES = {"llama", "qwen", "deepseek", "mistral", "gpt-oss", "phi"}


def parse_openrouter(raw: RawCatalog) -> list[ParsedEndpoint]:
    """422 rows on 2026-08-21. pricing.overrides[] carries BOTH non-flat shapes:
    {utc_start, utc_end} time-of-day bands and {min_prompt_tokens} cliffs."""
    out = []
    for m in raw.payload.get("data", []):
        pricing = m.get("pricing") or {}
        arch = m.get("architecture") or {}
        params = m.get("supported_parameters") or []
        inputs = arch.get("input_modalities") or []
        top = m.get("top_provider") or {}
        family = _family_of(m["id"])

        out.append(ParsedEndpoint(
            source="openrouter",
            provider_slug="openrouter",
            provider_model_id=m["id"],
            model_slug=(m.get("canonical_slug") or m["id"]).split("/")[-1],
            family=family,
            ctx_in=int(top.get("context_length") or m.get("context_length") or 8192),
            max_out=top.get("max_completion_tokens"),
            caps={
                "tools": "tools" in params,
                "parallel_tools": "parallel_tool_calls" in params,
                "json": "response_format" in params,
                "strict_schema": "structured_outputs" in params,
                "vision": "image" in inputs,
                "audio": "audio" in inputs,
                "pdf": "file" in inputs,
                "temperature": "temperature" in params,
                "top_p": "top_p" in params,
                "reasoning_effort": "reasoning_effort" in params,
                "reasoning_budget": "reasoning" in params,
            },
            supported_params=params,
            usd_in=_dec(pricing.get("prompt")),
            usd_out=_dec(pricing.get("completion")),
            usd_cache_read=_dec(pricing.get("input_cache_read")),
            usd_cache_write=_dec(pricing.get("input_cache_write")),
            usd_reasoning=_dec(pricing.get("internal_reasoning")),
            overrides=list(pricing.get("overrides") or []),
            expires_at=_parse_date(m.get("expiration_date")),
            open_weights=bool(m.get("hugging_face_id")) or family in _OPEN_WEIGHT_FAMILIES,
            knowledge_cutoff=_parse_date(m.get("knowledge_cutoff")),
            # Section 7: raw traces exist only on open weights. Anything else is a
            # summariser's output or an opaque blob, and conflating them makes
            # every downstream drift number meaningless.
            cot=_cot_tier(family, params, bool(m.get("hugging_face_id"))),
        ))
    return out


def parse_vercel(raw: RawCatalog) -> list[ParsedEndpoint]:
    """351 rows on 2026-08-21. Carries zdr: all|some|none and no_training, which
    no other free source publishes machine-readably."""
    out = []
    for m in raw.payload.get("data", []):
        if m.get("type") not in (None, "language"):
            continue
        pricing = m.get("pricing") or {}
        params = m.get("supported_parameters") or []
        mod = m.get("modalities") or {}
        inputs = mod.get("input") or []
        tags = m.get("tags") or []
        family = _family_of(m["id"])

        out.append(ParsedEndpoint(
            source="vercel",
            provider_slug="vercel",
            provider_model_id=m["id"],
            model_slug=m["id"].split("/")[-1],
            family=family,
            ctx_in=int(m.get("context_window") or 8192),
            max_out=m.get("max_tokens"),
            caps={
                "tools": "tools" in params or "tool-use" in tags,
                "parallel_tools": "parallel_tool_calls" in params,
                "json": "response_format" in params,
                "strict_schema": "structured_outputs" in params,
                "vision": "image" in inputs,
                "audio": "audio" in inputs,
                "pdf": "pdf" in inputs or "file" in inputs,
                "temperature": bool(m.get("temperature", True)),
                "top_p": "top_p" in params,
                "reasoning_effort": bool(m.get("reasoning_options")),
                "reasoning_budget": "reasoning" in params,
            },
            supported_params=params,
            # "all" is the only value that means every route is ZDR. "some" is not
            # a yes: a request that must be ZDR cannot be served by "sometimes".
            zdr=(m.get("zdr") == "all"),
            no_training=(m.get("no_training") == "all"),
            usd_in=_dec(pricing.get("input")),
            usd_out=_dec(pricing.get("output")),
            usd_cache_read=_dec(pricing.get("input_cache_read") or pricing.get("cache_read")),
            open_weights=family in _OPEN_WEIGHT_FAMILIES,
            knowledge_cutoff=_parse_date(m.get("knowledge")),
            released_at=_epoch_date(m.get("released")),
            cot=_cot_tier(family, params, family in _OPEN_WEIGHT_FAMILIES),
        ))
    return out


def parse_anthropic(raw: RawCatalog) -> list[ParsedEndpoint]:
    """UNVERIFIED against a live response -- no ANTHROPIC_API_KEY was available.

    Written against the documented capabilities object. Note the plan's warning:
    the documented example shows max_input_tokens: 0 for claude-opus-5, which is a
    doc placeholder, so ctx_in falls back rather than trusting a zero. Anthropic
    carries no pricing at all, so these rows never contribute a price -- they
    contribute CAPABILITIES, which is the richest of any provider.

    `python -m switchboard.catalog.verify --live` snapshots a real payload when
    the key exists. Until then, tests/fixtures/catalog/anthropic_documented.json
    is the documented placeholder, not a live capture.
    """
    out = []
    for m in raw.payload.get("data", []):
        caps = m.get("capabilities") or {}
        thinking = (caps.get("thinking") or {}).get("types") or {}
        ctx = m.get("max_input_tokens") or 0
        out.append(ParsedEndpoint(
            source="anthropic",
            provider_slug="anthropic",
            provider_model_id=m["id"],
            model_slug=m["id"],
            family="claude",
            api_path="/v1/messages",
            wire="anthropic_messages",
            # Lane B: reachable only by passthrough, because normalized Chat
            # Completions cannot drive extended thinking on current Claude at all.
            lane="passthrough",
            ctx_in=int(ctx) if ctx else 200_000,
            max_out=m.get("max_output_tokens"),
            caps={
                "tools": True,
                "json": bool(caps.get("structured_outputs")),
                "strict_schema": bool(caps.get("structured_outputs")),
                "vision": bool(caps.get("image_input")),
                "pdf": bool(caps.get("pdf_input")),
                "batch": bool(caps.get("batch")),
                # Section 4: these now 400 on Claude 4.7+. Recorded as FALSE so the
                # transport strips them rather than discovering it per request.
                "temperature": False,
                "top_p": False,
                "reasoning_effort": bool(caps.get("effort")),
                "reasoning_budget": bool(thinking.get("enabled")) and not bool(thinking.get("adaptive")),
            },
            cot="summary",
        ))
    return out


def parse_openai(raw: RawCatalog) -> list[ParsedEndpoint]:
    """UNVERIFIED against a live response -- no OPENAI_API_KEY was available.

    /v1/models carries id, object, created, owned_by, shutdown_date and NO
    capability data whatsoever, so these rows exist only to DISCOVER model ids.
    Capabilities come from the vendored registry and the compat probe suite.

    `python -m switchboard.catalog.verify --live` snapshots when the key exists.
    tests/fixtures/catalog/openai_documented.json is the documented five-field
    shape, not a live capture.
    """
    out = []
    for m in raw.payload.get("data", []):
        mid = m.get("id", "")
        if not mid.startswith(("gpt", "o", "chatgpt")):
            continue
        out.append(ParsedEndpoint(
            source="openai",
            provider_slug="openai",
            provider_model_id=mid,
            model_slug=mid,
            family=_family_of(mid),
            caps={},
        ))
    return out


PARSERS = {
    "openrouter": parse_openrouter,
    "vercel": parse_vercel,
    "anthropic": parse_anthropic,
    "openai": parse_openai,
}


def _cot_tier(family: str, params: list[str], open_weights: bool) -> str:
    """What this endpoint returns when asked for reasoning.

    Raw chain of thought exists on roughly one endpoint in twenty. Every major
    closed provider returns a summariser's output or an opaque blob. Recording the
    tier is what stops a summariser change from being read as model drift.
    """
    reasons = "reasoning" in params or "include_reasoning" in params or "reasoning_effort" in params
    if not reasons:
        return "none"
    if open_weights or family == "deepseek":
        return "raw"
    return "summary"


def _parse_date(v: Any) -> date | None:
    if not v:
        return None
    s = str(v)
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _epoch_date(v: Any) -> date | None:
    try:
        return datetime.fromtimestamp(int(v), tz=timezone.utc).date()
    except (TypeError, ValueError, OSError):
        return None
