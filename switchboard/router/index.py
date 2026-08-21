"""The index view the router reads: endpoints, cells, policy.

Read-only lookup, p50 well under the 25ms budget, no model call. Held in memory
and refreshed on a timer: the live fit is immutable, so a snapshot cannot go
half-stale mid-request, and every decision records the exact `fit_id` it used.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal

from switchboard import db
from switchboard.pricing import Price
from switchboard.router.policy import Policy, policy_from_row
from switchboard.router.types import Caps, Cell, Endpoint

ENDPOINT_SQL = """
SELECT e.id, e.provider_model_id, e.api_path, e.wire::text, e.lane::text,
       e.quantization, e.ctx_in, e.max_out,
       e.cap_tools, e.cap_parallel_tools, e.cap_json, e.cap_strict_schema,
       e.cap_vision, e.cap_audio, e.cap_pdf, e.cap_streaming, e.cap_batch,
       e.cap_cache, e.cap_temperature, e.cap_top_p,
       e.cap_reasoning_effort, e.cap_reasoning_budget, e.supported_params,
       e.zdr, e.no_training, e.circuit, e.state::text,
       e.ratelimit_bucket,
       m.slug AS model_slug, m.covered_model,
       f.slug AS family, f.tier,
       p.slug AS provider,
       pr.id AS price_id, pr.usd_in, pr.usd_out, pr.usd_cache_read,
       pr.usd_cache_write, pr.usd_reasoning, pr.batch_discount, pr.overrides
FROM endpoint e
JOIN model m         ON m.id = e.model_id
JOIN model_family f  ON f.id = m.family_id
JOIN provider p      ON p.id = e.provider_id
-- Only a CONFIRMED price is allowed to influence routing. Prices are
-- hand-maintained on most providers and a stale one can invert a cost ranking
-- with no error anywhere, so two-source agreement gates the join.
LEFT JOIN price pr   ON pr.endpoint_id = e.id
                     AND pr.effective_to IS NULL
                     AND pr.confirmed
WHERE e.enabled
-- Deterministic order is load-bearing, not cosmetic. With a cold index dozens of
-- endpoints share an identical static-tier utility, so the argmax among them is
-- settled by list position. Without ORDER BY, Postgres may return those rows in a
-- different order after a vacuum or a plan change and the router would silently
-- start choosing a different model for identical traffic -- indistinguishable
-- from drift, and impossible to reproduce from the log.
ORDER BY e.id
"""

CELL_SQL = """
SELECT endpoint_id, task_type_id, difficulty, n_scored, n_infra_fail,
       quality, quality_raw, quality_lo, quality_hi,
       p50_latency_ms, p95_latency_ms, usd_per_case,
       refusal_rate, schema_ok_rate, tool_ok_rate, norm_loss
FROM index_cell WHERE fit_id = %s
"""


def _caps(r: dict) -> Caps:
    return Caps(
        tools=r["cap_tools"], parallel_tools=r["cap_parallel_tools"],
        json=r["cap_json"], strict_schema=r["cap_strict_schema"],
        vision=r["cap_vision"], audio=r["cap_audio"], pdf=r["cap_pdf"],
        streaming=r["cap_streaming"], batch=r["cap_batch"], cache=r["cap_cache"],
        temperature=r["cap_temperature"], top_p=r["cap_top_p"],
        reasoning_effort=r["cap_reasoning_effort"],
        reasoning_budget=r["cap_reasoning_budget"],
    )


def _endpoint(r: dict) -> Endpoint:
    price = None
    if r.get("usd_in") is not None:
        price = Price.from_row(r)
    return Endpoint(
        id=r["id"], model_slug=r["model_slug"], family=r["family"], tier=r["tier"],
        provider=r["provider"], provider_model_id=r["provider_model_id"],
        api_path=r["api_path"], wire=r["wire"], lane=r["lane"],
        quantization=r["quantization"], ctx_in=r["ctx_in"], max_out=r["max_out"],
        caps=_caps(r), zdr=r["zdr"], no_training=r["no_training"],
        circuit=r["circuit"], state=r["state"], ratelimit_bucket=r["ratelimit_bucket"],
        price=price, covered_model=r["covered_model"],
    )


def _cell(r: dict) -> Cell:
    return Cell(
        endpoint_id=r["endpoint_id"], task_type_id=r["task_type_id"],
        difficulty=r["difficulty"], n_scored=r["n_scored"],
        n_infra_fail=r["n_infra_fail"],
        quality=float(r["quality"]), quality_raw=float(r["quality_raw"]),
        quality_lo=float(r["quality_lo"]), quality_hi=float(r["quality_hi"]),
        p50_latency_ms=r["p50_latency_ms"], p95_latency_ms=r["p95_latency_ms"],
        usd_per_case=None if r["usd_per_case"] is None else Decimal(str(r["usd_per_case"])),
        refusal_rate=float(r["refusal_rate"] or 0.0),
        schema_ok_rate=float(r["schema_ok_rate"] if r["schema_ok_rate"] is not None else 1.0),
        tool_ok_rate=float(r["tool_ok_rate"] if r["tool_ok_rate"] is not None else 1.0),
        norm_loss=r["norm_loss"],
    )


@dataclass
class IndexView:
    fit_id: str | None = None
    endpoints: list[Endpoint] = field(default_factory=list)
    cells: dict[tuple[int, str, int], Cell] = field(default_factory=dict)
    policy: Policy = field(default_factory=Policy)
    price_ids: dict[int, int] = field(default_factory=dict)
    loaded_at: float = 0.0

    def cell(self, endpoint_id: int, task: str, difficulty: int) -> Cell | None:
        c = self.cells.get((endpoint_id, task, difficulty))
        if c is not None:
            return c
        # Difficulty is ordinal, so an adjacent bucket is a defensible fallback --
        # but only ONE step, and never across tasks. Two steps away is a different
        # question being answered by the wrong evidence.
        for d in (difficulty - 1, difficulty + 1):
            c = self.cells.get((endpoint_id, task, d))
            if c is not None:
                return c
        return None

    def by_id(self, endpoint_id: int) -> Endpoint | None:
        return next((e for e in self.endpoints if e.id == endpoint_id), None)


def load() -> IndexView:
    """Load the live fit. If no fit is live, the view is still fully usable --
    every cell lookup misses and the router runs entirely off the static tier
    table, which is the intended P0/P1 behaviour rather than a degraded mode."""
    rows = db.fetchall(ENDPOINT_SQL)
    endpoints = [_endpoint(r) for r in rows]
    price_ids = {r["id"]: r["price_id"] for r in rows if r.get("price_id")}

    fit = db.fetchone("SELECT id::text AS id FROM fit WHERE live LIMIT 1")
    fit_id = fit["id"] if fit else None
    cells: dict[tuple[int, str, int], Cell] = {}
    if fit_id:
        for r in db.fetchall(CELL_SQL, (fit_id,)):
            c = _cell(r)
            cells[(c.endpoint_id, c.task_type_id, c.difficulty)] = c

    prow = db.fetchone("SELECT * FROM policy WHERE live LIMIT 1")
    tiers: dict[str, dict[str, float]] = {}
    for r in db.fetchall("SELECT task_type_id, tier, utility FROM static_tier"):
        tiers.setdefault(r["task_type_id"], {})[r["tier"]] = float(r["utility"])
    policy = policy_from_row(prow, tiers) if prow else Policy(static_tier=tiers)

    return IndexView(fit_id=fit_id, endpoints=endpoints, cells=cells,
                     policy=policy, price_ids=price_ids, loaded_at=time.time())


class IndexCache:
    """Refreshed on a timer rather than per request.

    The fit is immutable and versioned, so serving a slightly old snapshot is
    correct-by-construction: whichever version decided a request is the version
    recorded against it, and a mid-flight swap cannot produce a decision that
    references a fit it did not actually use.

    The refresh runs in a BACKGROUND task and the stale view keeps serving while
    it does. Reloading synchronously on the request that happens to find the view
    expired is what produced a measured p50 of 4.7ms against a p95 of 57ms -- the
    median was fine and one request per TTL wore the entire index load. A latency
    budget that only the unlucky request violates is still violated.
    """

    def __init__(self, ttl_s: float = 30.0):
        self.ttl_s = ttl_s
        self._view: IndexView | None = None
        self._refreshing = False

    def get(self) -> IndexView:
        if self._view is None:
            # Cold start is the one case that must block: there is nothing stale
            # to serve, and routing off an empty endpoint list would eliminate
            # every candidate and 400 the request.
            self._view = load()
            return self._view
        if not self._refreshing and (time.time() - self._view.loaded_at) > self.ttl_s:
            self._start_refresh()
        return self._view

    def _start_refresh(self) -> None:
        self._refreshing = True
        try:
            import asyncio

            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No event loop (tests, CLI): fall back to a synchronous reload rather
            # than silently never refreshing.
            try:
                self._view = load()
            finally:
                self._refreshing = False
            return

        async def _refresh() -> None:
            try:
                self._view = await asyncio.to_thread(load)
            except Exception:  # noqa: BLE001 -- a failed refresh keeps the old view
                pass
            finally:
                self._refreshing = False

        loop.create_task(_refresh())

    def invalidate(self) -> None:
        self._view = None
