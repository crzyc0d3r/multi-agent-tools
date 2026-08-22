"""Catalog sync: poll, snapshot, reconcile, and gate prices on two-source agreement.

Three clocks, three failure modes (section 10):

  * stale PRICES lose money silently and can invert a cost ranking with no error
    anywhere -- so a price change requires TWO-SOURCE AGREEMENT before it takes
    routing effect;
  * stale CAPABILITIES produce hard 400s, which are at least loud;
  * stale QUALITY produces bad routing nobody ever detects.

Raw payloads are snapshotted verbatim first, so the catalog can be re-derived
without re-polling and a parser bug is repairable rather than a lost fetch.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from typing import Iterable

from switchboard import db
from switchboard.catalog import registry as registry_mod
from switchboard.catalog.sources import PARSERS, ParsedEndpoint, RawCatalog, fetch_all

# Tier assignment is a routing prior, not a marketing label: it is the shrinkage
# target and the static-tier fallback, so it is derived from price, which is the
# one signal every provider publishes and none can fudge.
def _tier_from_price(usd_in: Decimal | None, usd_out: Decimal | None) -> str:
    if usd_in is None:
        return "mid"
    per_m = float(usd_in) * 1_000_000
    if per_m >= 8:
        return "frontier"
    if per_m >= 3:
        return "high"
    if per_m >= 1:
        return "mid"
    if per_m >= 0.25:
        return "cheap"
    return "fast"


def snapshot(raw: RawCatalog) -> None:
    db.execute(
        """INSERT INTO catalog_snapshot (source, fetched_at, http_status, payload, payload_sha)
           VALUES (%s, %s, %s, %s, %s)""",
        (raw.source, raw.fetched_at, raw.http_status, json.dumps(raw.payload), raw.sha),
    )


def _upsert_provider(slug: str, kind: str) -> int:
    row = db.fetchone(
        """INSERT INTO provider (slug, kind) VALUES (%s, %s)
           ON CONFLICT (slug) DO UPDATE SET kind = EXCLUDED.kind
           RETURNING id""",
        (slug, kind),
    )
    return row["id"]


def _upsert_family(slug: str, tier: str) -> int:
    row = db.fetchone(
        """INSERT INTO model_family (slug, vendor, tier) VALUES (%s, %s, %s)
           ON CONFLICT (slug) DO UPDATE SET tier = EXCLUDED.tier
           RETURNING id""",
        (slug, slug, tier),
    )
    return row["id"]


def _upsert_model(p: ParsedEndpoint, family_id: int) -> int:
    # Anthropic's dateless ids from the 4.6 generation on are PINNED SNAPSHOTS,
    # not evergreen pointers: claude-opus-5 will never silently upgrade, so new
    # models must be DISCOVERED by polling. Other providers do the opposite and
    # ship silent updates behind a stable alias. Which one this is changes what a
    # score shift means, so it is recorded rather than assumed.
    stability = "pinned_snapshot" if p.family == "claude" else "unknown"
    # Door 5: Covered Models mandate 30-day retention and cannot use ZDR.
    covered = any(t in p.model_slug for t in ("fable", "mythos"))
    row = db.fetchone(
        """INSERT INTO model (family_id, slug, id_stability, open_weights,
                              knowledge_cutoff, released_at, covered_model)
           VALUES (%s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (slug) DO UPDATE SET
             open_weights = model.open_weights OR EXCLUDED.open_weights,
             knowledge_cutoff = COALESCE(EXCLUDED.knowledge_cutoff, model.knowledge_cutoff),
             covered_model = model.covered_model OR EXCLUDED.covered_model
           RETURNING id""",
        (family_id, p.model_slug, stability, p.open_weights,
         p.knowledge_cutoff, p.released_at, covered),
    )
    return row["id"]


ENDPOINT_UPSERT = """
INSERT INTO endpoint
  (model_id, provider_id, provider_model_id, api_path, wire, lane, quantization,
   ctx_in, max_out, cap_tools, cap_parallel_tools, cap_json, cap_strict_schema,
   cap_vision, cap_audio, cap_pdf, cap_batch, cap_temperature, cap_top_p,
   cap_reasoning_effort, cap_reasoning_budget, supported_params, zdr,
   no_training, cot, last_seen_at)
VALUES (%(model_id)s, %(provider_id)s, %(pmid)s, %(api_path)s, %(wire)s, %(lane)s,
        %(quant)s, %(ctx_in)s, %(max_out)s, %(tools)s, %(parallel_tools)s, %(json)s,
        %(strict_schema)s, %(vision)s, %(audio)s, %(pdf)s, %(batch)s, %(temperature)s,
        %(top_p)s, %(reasoning_effort)s, %(reasoning_budget)s, %(params)s, %(zdr)s,
        %(no_training)s, %(cot)s, now())
ON CONFLICT (provider_id, provider_model_id, api_path, quantization) DO UPDATE SET
  ctx_in = EXCLUDED.ctx_in, max_out = EXCLUDED.max_out,
  cap_tools = EXCLUDED.cap_tools, cap_parallel_tools = EXCLUDED.cap_parallel_tools,
  cap_json = EXCLUDED.cap_json, cap_strict_schema = EXCLUDED.cap_strict_schema,
  cap_vision = EXCLUDED.cap_vision, cap_audio = EXCLUDED.cap_audio,
  cap_pdf = EXCLUDED.cap_pdf, cap_batch = EXCLUDED.cap_batch,
  cap_temperature = EXCLUDED.cap_temperature, cap_top_p = EXCLUDED.cap_top_p,
  cap_reasoning_effort = EXCLUDED.cap_reasoning_effort,
  cap_reasoning_budget = EXCLUDED.cap_reasoning_budget,
  supported_params = EXCLUDED.supported_params,
  zdr = EXCLUDED.zdr, no_training = EXCLUDED.no_training, cot = EXCLUDED.cot,
  last_seen_at = now()
RETURNING id
"""


def _upsert_endpoint(p: ParsedEndpoint, model_id: int, provider_id: int) -> int:
    c = p.caps
    row = db.fetchone(ENDPOINT_UPSERT, {
        "model_id": model_id, "provider_id": provider_id, "pmid": p.provider_model_id,
        "api_path": p.api_path, "wire": p.wire, "lane": p.lane, "quant": p.quantization,
        "ctx_in": p.ctx_in, "max_out": p.max_out,
        "tools": c.get("tools", False), "parallel_tools": c.get("parallel_tools", False),
        "json": c.get("json", False), "strict_schema": c.get("strict_schema", False),
        "vision": c.get("vision", False), "audio": c.get("audio", False),
        "pdf": c.get("pdf", False), "batch": c.get("batch", False),
        "temperature": c.get("temperature", True), "top_p": c.get("top_p", True),
        "reasoning_effort": c.get("reasoning_effort", False),
        "reasoning_budget": c.get("reasoning_budget", False),
        "params": p.supported_params, "zdr": p.zdr, "no_training": p.no_training,
        "cot": p.cot,
    })
    return row["id"]


def _apply_price(endpoint_id: int, p: ParsedEndpoint, corroborated: bool) -> str:
    """Prices are versioned, never updated in place, and only a CORROBORATED price
    is allowed to influence routing.

    An uncorroborated price is still recorded -- it is evidence, and the next poll
    may confirm it -- but `confirmed=false` keeps it out of the router's join
    until a second source agrees.
    """
    if p.usd_in is None or p.usd_out is None:
        return "no_price"

    live = db.fetchone(
        """SELECT id, usd_in, usd_out, overrides, sources, confirmed
           FROM price WHERE endpoint_id = %s AND effective_to IS NULL""",
        (endpoint_id,),
    )
    same = (
        live
        and Decimal(str(live["usd_in"])) == p.usd_in
        and Decimal(str(live["usd_out"])) == p.usd_out
        and (live["overrides"] or []) == (p.overrides or [])
    )
    if same:
        srcs = sorted(set(live["sources"]) | {p.source})
        # A second source agreeing with the standing price is exactly what
        # promotes it into routing effect.
        db.execute(
            "UPDATE price SET sources = %s, confirmed = %s WHERE id = %s",
            (srcs, len(srcs) >= 2, live["id"]),
        )
        return "confirmed" if len(srcs) >= 2 else "pending"

    if live:
        db.execute("UPDATE price SET effective_to = now() WHERE id = %s", (live["id"],))

    db.execute(
        """INSERT INTO price (endpoint_id, usd_in, usd_out, usd_cache_read,
                              usd_cache_write, usd_reasoning, overrides, sources,
                              confirmed, expires_at)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (endpoint_id, p.usd_in, p.usd_out, p.usd_cache_read, p.usd_cache_write,
         p.usd_reasoning, json.dumps(p.overrides), [p.source], corroborated, p.expires_at),
    )
    return "new_confirmed" if corroborated else "new_pending"


def _corroboration_map(parsed: Iterable[ParsedEndpoint]) -> dict[tuple[str, str, str], set[str]]:
    """Cross-source agreement is keyed on (model_slug, usd_in, usd_out).

    Deliberately NOT keyed on the provider's model id: the same model reached via
    OpenRouter and via Vercel has different ids, and requiring the ids to match
    would mean no price is ever corroborated at all.
    """
    agree: dict[tuple[str, str, str], set[str]] = {}
    for p in parsed:
        if p.usd_in is None or p.usd_out is None:
            continue
        agree.setdefault((p.model_slug, str(p.usd_in), str(p.usd_out)), set()).add(p.source)
    return agree


def sync(include_authenticated: bool = True, *,
         register_litellm: bool = True, register_limit: int | None = None) -> dict:
    """One full catalog pass. Returns a summary rather than logging into the void.

    LiteLLM registration is POST /model/new against TRANSPORT_BASE_URL (documented
    for STORE_MODEL_IN_DB). A missing master key or a down transport is recorded
    in stats['errors'], not swallowed. Completions stay 502 until that step lands.
    """
    raws = fetch_all(include_authenticated=include_authenticated)
    stats = {"sources": {}, "endpoints": 0, "prices": {}, "errors": []}

    parsed: list[ParsedEndpoint] = []
    for raw in raws:
        snapshot(raw)
        if raw.http_status >= 400:
            stats["errors"].append(f"{raw.source}: HTTP {raw.http_status}")
            stats["sources"][raw.source] = 0
            continue
        try:
            rows = PARSERS[raw.source](raw)
        except Exception as exc:  # noqa: BLE001 -- one bad parser must not lose the rest
            stats["errors"].append(f"{raw.source}: parse failed: {exc}")
            stats["sources"][raw.source] = 0
            continue
        parsed.extend(rows)
        stats["sources"][raw.source] = len(rows)

    # Decision #4: reconcile against the vendored, SHA-pinned LiteLLM registry.
    # It FILLS GAPS -- most of the OpenAI rows, whose /v1/models carries no
    # capability data at all -- and never overwrites a live poll. A rising
    # conflict count is the signal that the pinned SHA has gone stale.
    try:
        reg = registry_mod.load()
        stats["registry"] = registry_mod.reconcile_all(parsed, reg)
        stats["registry"]["sha256"] = reg.sha256[:12]
        stats["registry"]["entries"] = reg.n
    except (OSError, ValueError) as exc:
        # A missing or re-pinned registry narrows the catalog; it must not lose
        # the poll that already succeeded.
        stats["errors"].append(f"registry: {exc}")

    agree = _corroboration_map(parsed)

    for p in parsed:
        kind = "gateway" if p.provider_slug in ("openrouter", "vercel") else "first_party"
        provider_id = _upsert_provider(p.provider_slug, kind)
        family_id = _upsert_family(p.family, _tier_from_price(p.usd_in, p.usd_out))
        model_id = _upsert_model(p, family_id)
        endpoint_id = _upsert_endpoint(p, model_id, provider_id)

        corroborated = len(agree.get((p.model_slug, str(p.usd_in), str(p.usd_out)), set())) >= 2
        result = _apply_price(endpoint_id, p, corroborated)
        stats["prices"][result] = stats["prices"].get(result, 0) + 1
        stats["endpoints"] += 1

    if register_litellm:
        from switchboard.catalog.litellm_register import RegisterError, register_from_catalog
        from switchboard.keys import present

        if not present("LITELLM_MASTER_KEY"):
            stats["errors"].append(
                "litellm register skipped: LITELLM_MASTER_KEY is empty. "
                "Completions 502 until models are registered: "
                "python -m switchboard.catalog.litellm_register --limit 8"
            )
        else:
            try:
                stats["litellm"] = register_from_catalog(limit=register_limit)
            except RegisterError as exc:
                stats["errors"].append(f"litellm register: {exc}")
    return stats


if __name__ == "__main__":
    import argparse
    from pprint import pprint

    ap = argparse.ArgumentParser(prog="switchboard.catalog.sync")
    ap.add_argument("--skip-litellm", action="store_true",
                    help="write Switchboard tables only; do not POST /model/new")
    ap.add_argument("--register-limit", type=int, default=None,
                    help="cap LiteLLM registrations (first slice)")
    ap.add_argument("--no-authenticated", action="store_true",
                    help="skip Anthropic/OpenAI even if keys exist")
    args = ap.parse_args()
    pprint(sync(include_authenticated=not args.no_authenticated,
                register_litellm=not args.skip_litellm,
                register_limit=args.register_limit))
