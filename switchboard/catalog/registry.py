"""Reconcile the polled catalog against the vendored LiteLLM registry.

Decision #4: `model_prices_and_context_window.json` is MIT, standalone, 3,165
entries with 36 `supports_*` flags and full tiered/cached pricing. It is the
asset that costs a year to rebuild -- consumed without adopting the dependency,
pinned by commit SHA so it can never move under us.

It is used to FILL GAPS, never to override a live poll. The gateways publish what
they will actually serve today; the registry is a static snapshot of what a model
is generally capable of. Where they disagree about capability the live source
wins, and the disagreement is reported rather than silently resolved -- a
registry that thinks an endpoint supports tools when the gateway says otherwise
is a 400 waiting to happen.

Prices from the registry are recorded as a THIRD corroborating source but never
as the sole basis for a price: it is a vendored file that only changes when
someone re-pins it, and a stale price loses money silently.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from switchboard.config import settings

# The registry's flag names -> our endpoint capability columns. Only flags the
# hard filter actually reads are mapped; the other ~25 are noise for routing.
FLAG_MAP = {
    "supports_function_calling": "tools",
    "supports_parallel_function_calling": "parallel_tools",
    "supports_response_schema": "json",
    "supports_native_streaming": "streaming",
    "supports_vision": "vision",
    "supports_audio_input": "audio",
    "supports_pdf_input": "pdf",
    "supports_prompt_caching": "cache",
    "supports_reasoning": "reasoning_budget",
    "supports_web_search": None,
}


@dataclass
class Registry:
    entries: dict[str, dict]
    sha256: str
    path: str

    @property
    def n(self) -> int:
        return len(self.entries)

    def lookup(self, provider_model_id: str, model_slug: str) -> dict | None:
        """Registry keys are provider-prefixed inconsistently, so try the id as
        given, then the bare slug, then a few common prefixes. Returning None is
        a perfectly good answer -- most third-party-hosted endpoints are absent."""
        for key in (provider_model_id, provider_model_id.split("/")[-1], model_slug):
            if key in self.entries:
                return self.entries[key]
        suffix = "/" + model_slug
        for key, value in self.entries.items():
            if key.endswith(suffix):
                return value
        return None


def load(path: str | None = None, *, verify_sha: bool = True) -> Registry:
    """Load the vendored registry and verify it is the pinned file.

    The SHA check is the point of vendoring: an unpinned registry silently
    becomes a moving dependency again, which is exactly what Decision #4 avoids.
    """
    p = Path(path or settings.registry_path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    if verify_sha:
        expected_file = p.with_suffix(p.suffix + ".sha256")
        if expected_file.exists():
            expected = expected_file.read_text().split()[0].strip()
            if expected != sha:
                raise ValueError(
                    f"vendored registry does not match its pinned sha256\n"
                    f"  expected {expected}\n  got      {sha}\n"
                    f"Re-pin deliberately rather than editing the vendored file."
                )

    data = json.loads(raw)
    # 'sample_spec' is the schema documentation entry, not a model.
    entries = {k: v for k, v in data.items() if isinstance(v, dict) and k != "sample_spec"}
    return Registry(entries, sha, str(p))


@dataclass
class Reconciliation:
    """What the registry added, and where the two sources disagree."""

    filled: dict[str, Any] = field(default_factory=dict)
    conflicts: list[tuple[str, Any, Any]] = field(default_factory=list)
    registry_price: dict[str, Decimal] | None = None
    matched: bool = False


def reconcile(parsed_caps: dict[str, bool], entry: dict | None,
              *, live_source: str) -> Reconciliation:
    """Fill capability gaps from the registry; never overwrite a live answer.

    A gap here is a capability the live source did not mention AT ALL -- which is
    most of them for OpenAI, whose /v1/models carries five fields and no
    capability data whatsoever. A `False` from a live poll is an answer, not a
    gap, and is left alone.
    """
    out = Reconciliation()
    if entry is None:
        return out
    out.matched = True

    for flag, column in FLAG_MAP.items():
        if column is None or flag not in entry:
            continue
        registry_value = bool(entry[flag])
        if column not in parsed_caps:
            out.filled[column] = registry_value
        elif parsed_caps[column] != registry_value:
            # Reported, not resolved. The live source wins because it describes
            # what will actually be served today.
            out.conflicts.append((column, parsed_caps[column], registry_value))

    if entry.get("input_cost_per_token") is not None:
        out.registry_price = {
            "usd_in": Decimal(str(entry["input_cost_per_token"])),
            "usd_out": Decimal(str(entry.get("output_cost_per_token") or 0)),
        }
    return out


def reconcile_all(parsed, registry: Registry) -> dict:
    """Reconcile a whole parsed catalog in memory, mutating capability dicts.

    Returns a summary rather than logging into the void: how many endpoints the
    registry actually knew about, how many gaps it filled, and -- the number
    worth watching -- how many capability conflicts it disagreed on. A rising
    conflict count means the pinned registry is going stale.
    """
    summary = {"matched": 0, "unmatched": 0, "filled": 0, "conflicts": 0,
               "price_corroborated": 0, "conflict_examples": []}

    for p in parsed:
        entry = registry.lookup(p.provider_model_id, p.model_slug)
        r = reconcile(p.caps, entry, live_source=p.source)
        if not r.matched:
            summary["unmatched"] += 1
            continue

        summary["matched"] += 1
        p.caps.update(r.filled)
        summary["filled"] += len(r.filled)
        summary["conflicts"] += len(r.conflicts)
        for column, live, reg in r.conflicts[:1]:
            if len(summary["conflict_examples"]) < 10:
                summary["conflict_examples"].append(
                    {"model": p.model_slug, "capability": column,
                     "live": live, "registry": reg, "source": p.source}
                )

        # Third-source corroboration only. Never the sole basis for a price.
        if r.registry_price and p.usd_in is not None:
            if r.registry_price["usd_in"] == p.usd_in:
                summary["price_corroborated"] += 1

    return summary


def missing_from_registry(parsed, registry: Registry) -> list[str]:
    """Endpoints the registry has never heard of.

    Expected and fine: third-party hosts and brand-new models. Worth watching as
    a ratio -- if it climbs, the pinned SHA is old enough to re-resolve.
    """
    return [p.provider_model_id for p in parsed
            if registry.lookup(p.provider_model_id, p.model_slug) is None]
