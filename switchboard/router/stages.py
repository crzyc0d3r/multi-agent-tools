"""The four routing stages. No LLM call anywhere on this path.

Target p50 under ~25ms before the upstream request goes out. If requests were
classified with an LLM call, a model call would have been added to every request
and most of the point given back.

Every function here is pure: no I/O, no clock beyond an injected `now`, no
database. `app.py` supplies the index and policy; this module only decides.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import Decimal
from typing import Callable, Iterable, Sequence

from switchboard.pricing import Price, cost_fn
from switchboard.router.errors import NoFeasibleModel
from switchboard.router.policy import Policy
from switchboard.router.types import Cell, Decision, Endpoint, RequestFeatures, Scored

# How much dearer than the dearest priced candidate an unpriced one is assumed to
# be. Above 1.0 so it also loses the tie-break, which sorts on cost.
UNPRICED_PENALTY = Decimal("1.5")

Classifier = Callable[[RequestFeatures], tuple[str, float, int]]
CellLookup = Callable[[int, str, int], "Cell | None"]


# --- stage 2: hard filter ----------------------------------------------------


def hard_filter(
    req: RequestFeatures, endpoints: Iterable[Endpoint]
) -> tuple[list[Endpoint], list[tuple[Endpoint, str]]]:
    """A CONSTRAINT SOLVER, not a ranker. No scoring happens here.

    A request with 300k of context, an image, a strict schema, a latency SLO and a
    residency requirement eliminates most of the catalog before quality is ever
    consulted. Order matters only for the elimination REASON recorded against each
    candidate, which is the counterfactual half of the log nobody keeps.
    """
    need = req.context_needed
    cands: list[Endpoint] = []
    killed: list[tuple[Endpoint, str]] = []

    for e in endpoints:
        c = e.caps
        if e.ctx_in < need:
            killed.append((e, "context"))
        elif req.tools and not c.tools:
            killed.append((e, "tools"))
        elif req.parallel_tools and not c.parallel_tools:
            killed.append((e, "parallel_tools"))
        elif req.schema and not c.json:
            killed.append((e, "schema"))
        elif req.strict_schema and not c.strict_schema:
            killed.append((e, "strict_schema"))
        elif req.images and not c.vision:
            killed.append((e, "vision"))
        elif req.audio and not c.audio:
            killed.append((e, "audio"))
        elif req.pdf and not c.pdf:
            killed.append((e, "pdf"))
        elif req.streaming and not c.streaming:
            killed.append((e, "streaming"))
        elif req.zdr and not e.zdr:
            killed.append((e, "zdr"))
        # Door 5: Covered Models mandate 30-day retention and CANNOT do ZDR. A
        # non-conforming org gets a 400 invalid_request_error from the provider,
        # so this must be eliminated here rather than discovered at dispatch.
        elif req.zdr and e.covered_model:
            killed.append((e, "covered_model_no_zdr"))
        # THE LANE RULE (section 2). If this endpoint is only reachable by
        # passthrough and the caller speaks OpenAI shape, it is INFEASIBLE, not
        # merely worse: the client would receive named SSE events it cannot parse,
        # usage split across message_start/message_delta, and stop_reason values
        # (pause_turn) with no honest OpenAI equivalent at all. Lane belongs in the
        # hard filter, never in the scorer.
        elif e.lane == "passthrough" and not req.accepts_anthropic:
            killed.append((e, "lane"))
        elif req.allowed_providers is not None and e.provider not in req.allowed_providers:
            killed.append((e, "provider_not_allowed"))
        # Section 7: the endpoint state machine's only routing hook. Tiers never
        # de-rank on their own; only a paired outcome eval opens the circuit.
        elif e.circuit == "open":
            killed.append((e, "circuit"))
        else:
            cands.append(e)

    return cands, killed


# --- stage 3: score ----------------------------------------------------------


def _z(values: Sequence[float]) -> list[float]:
    """Weighted z-scores, not raw units: quality, cost and latency live on
    incomparable scales, and a raw weighted sum lets cost dominate everything.

    A zero-variance axis contributes nothing rather than exploding -- when every
    candidate costs the same, cost should not decide.
    """
    n = len(values)
    if n == 0:
        return []
    mu = sum(values) / n
    var = sum((v - mu) ** 2 for v in values) / n
    if var <= 1e-12:
        return [0.0] * n
    sd = math.sqrt(var)
    return [(v - mu) / sd for v in values]


def _log(x: float) -> float:
    return math.log(max(x, 1e-9))


def estimate_usd(e: Endpoint, req: RequestFeatures, now: datetime) -> Decimal | None:
    """Cost is a FUNCTION of (endpoint, prompt tokens, expected output, now).

    Estimated pre-dispatch because the xAI cliff reprices the whole request at a
    threshold -- you cannot discover that after the fact and still route on it.

    Returns None when the endpoint has no CONFIRMED price. It does not return
    zero: a price awaiting two-source corroboration is an unknown, and scoring an
    unknown as free is how `auto:cheap` picks the most expensive model in the
    catalog. Observed doing exactly that -- o3-pro won a classify_route request,
    because 624 of 658 endpoints were unpriced and therefore all tied at $0.
    """
    if e.price is None:
        return None
    return cost_fn(
        e.price,
        prompt_tokens=req.prompt_tokens,
        output_tokens=req.max_tokens,
        at=now,
    ).usd_total


def score(
    cands: Sequence[Endpoint],
    req: RequestFeatures,
    policy: Policy,
    cell_of: CellLookup,
    task: str,
    difficulty: int,
    now: datetime,
    explore_budget_left: bool = False,
) -> list[Scored]:
    """Read-only lookup against the index. Never evaluates anything live.

    Cold start is the important branch: where a cell is missing or under the
    min-n gate, the hand-written static tier table is the PRIMARY path and the
    index only ever OVERRIDES it. An empty index therefore still routes sanely,
    which is what makes P2 shippable before P1's sweep has finished.
    """
    w = policy.weights_for(req.model)
    cells = [cell_of(e.id, task, difficulty) for e in cands]
    raw_usd = [estimate_usd(e, req, now) for e in cands]

    # An endpoint we cannot price is scored as the MOST expensive thing on the
    # table, not the cheapest. We do not know that it is cheap, and the failure is
    # asymmetric: assuming free routes cost-sensitive traffic straight at it,
    # while assuming dear only costs us a model we could not price anyway.
    known = [u for u in raw_usd if u is not None]
    unpriced_cost = (max(known) * UNPRICED_PENALTY) if known else Decimal(1)
    usd = [u if u is not None else unpriced_cost for u in raw_usd]

    # The min-n gate. Below it a cell exists but may not WIN: a lucky 5-item 0.99
    # is not evidence, and an argmax that believes it is makes the router worse
    # than random on the tail.
    eligible = {
        i for i, c in enumerate(cells) if c is not None and c.n_scored >= policy.min_n
    }

    # Cold and measured candidates must land on ONE scale or they cannot be
    # compared at all. A cold candidate's quality estimate is its static tier
    # value -- the hand-written table is the PRIMARY path and a measured cell
    # simply OVERRIDES the guess. Crucially, a cold candidate can never be
    # LUCKY: it gets its family's prior, never an observed outlier.
    quality_est = [
        float(cells[i].quality) if i in eligible else policy.static_tier_utility(e.tier, task)
        for i, e in enumerate(cands)
    ]
    # Latency is unknown for a cold cell; the candidate-set median is the neutral
    # stand-in, so a missing measurement neither rewards nor punishes.
    known_lat = sorted(c.p95_latency_ms for c in cells if c and c.p95_latency_ms)
    median_lat = known_lat[len(known_lat) // 2] if known_lat else 1
    latency_est = [
        float(cells[i].p95_latency_ms or median_lat) if cells[i] else float(median_lat)
        for i in range(len(cands))
    ]
    # Risk is only observed on a measured cell. Cold cells carry a small prior
    # rather than zero -- unmeasured is not the same as flawless.
    risk_est = [
        (cells[i].refusal_rate + (1.0 - cells[i].schema_ok_rate)) if i in eligible
        else policy.cold_risk_prior
        for i in range(len(cands))
    ]

    # Weighted z-scores across the WHOLE candidate set: quality, cost and latency
    # live on incomparable native scales, and a raw weighted sum lets cost dominate.
    #
    # Risk is z-scored too, which the plan's pseudocode does not do. Leaving it in
    # raw units (0..2) alongside three sigma-scale terms makes the four weights
    # non-comparable -- w.risk=0.6 would mean something different from w.quality=1.0
    # and nobody tuning the vector could tell. All four axes, one scale.
    zq = _z(quality_est)
    zc = _z([_log(float(u)) for u in usd])
    zl = _z([_log(v) for v in latency_est])
    zr = _z(risk_est)

    out: list[Scored] = []
    for i, e in enumerate(cands):
        u = w.quality * zq[i] - w.cost * zc[i] - w.latency * zl[i] - w.risk * zr[i]
        src = "index" if i in eligible else "static_tier"
        if src == "static_tier" and explore_budget_left:
            u += policy.explore_bonus
        out.append(
            Scored(
                endpoint=e,
                utility=u,
                # A cell below the gate is NOT attached: everything downstream --
                # the tie rule, the cascade floor -- must treat it as absent
                # evidence rather than as a weak measurement.
                cell=cells[i] if i in eligible else None,
                usd=usd[i],
                priced=raw_usd[i] is not None,
                p95_latency_ms=(cells[i].p95_latency_ms if cells[i] else None),
                source=src,
            )
        )

    # Ties broken on endpoint id so the ordering is total and reproducible: a
    # decision replayed from the log must reach the same candidate list.
    out.sort(key=lambda s: (-s.utility, s.endpoint.id))
    return out


# --- stage 3b: overlapping intervals mean TIE --------------------------------


def ci_overlaps(a: Cell | None, b: Cell | None) -> bool:
    """Two cells tie when their bootstrap intervals overlap.

    A cold cell (no interval) never ties with a measured one -- claiming a tie
    from an absence of evidence is exactly the winner's curse this rule exists to
    prevent.
    """
    if a is None or b is None:
        return False
    return a.quality_lo <= b.quality_hi and b.quality_lo <= a.quality_hi


def break_ties(scored: Sequence[Scored]) -> tuple[Scored, str | None]:
    """The rule that stops the router chasing noise.

    At realistic cell sizes the top models are statistically indistinguishable:
    50 items resolves nothing finer than ~18pp, 200 items ~9pp. When intervals
    overlap, quality is a TIE and the decision falls through to cost, then p95
    latency -- which turns a statistical limitation into the cost-saving feature.
    """
    if not scored:
        raise NoFeasibleModel("no candidates to rank")
    top = scored[0]
    ties = [s for s in scored if s is top or ci_overlaps(s.cell, top.cell)]
    if len(ties) <= 1:
        return top, None

    cheapest = min(ties, key=lambda s: (s.usd, s.p95_latency_ms or 0))
    if cheapest is top:
        return top, None
    # Which axis actually decided it, for the log.
    axis = "cost" if cheapest.usd != top.usd else "latency"
    return cheapest, axis


# --- stage 4: cascade --------------------------------------------------------


def pick_cascade(
    scored: Sequence[Scored], top: Scored, policy: Policy, task: str
) -> Scored | None:
    """Biggest cost lever, and only honest where a DETERMINISTIC verifier exists.

    Never cascade on an LLM judge -- that puts a judge back on the hot path, which
    is the thing the whole design is arranged to avoid. Only tasks flagged
    verifiable (tests run, SQL matches, schema validates) are eligible.
    """
    if not policy.cascade or task not in policy.verifiable:
        return None
    floor = policy.floor_for(task)
    below = [
        s
        for s in scored
        if s is not top and s.cell is not None and s.cell.quality >= floor
    ]
    if not below:
        return None
    cheap = min(below, key=lambda s: s.usd)
    return cheap if cheap.usd < top.usd else None


# --- the whole decision ------------------------------------------------------


def route(
    req: RequestFeatures,
    endpoints: Sequence[Endpoint],
    policy: Policy,
    cell_of: CellLookup,
    classify: Classifier,
    *,
    pinned: Endpoint | None = None,
    fit_id: str | None = None,
    now: datetime | None = None,
    explore_budget_left: bool = False,
) -> Decision:
    now = now or datetime.now(timezone.utc)

    # -- 0. OVERRIDE / STICKINESS --------------------------------------------
    # Routing is a per-CONVERSATION decision, not a per-request one. Switching
    # models on turn two throws away the prompt cache and re-pays full input
    # price, which can make the "cheaper" model more expensive in aggregate. It
    # also strands provider-native conversation state and signed thinking blocks.
    if req.model not in policy.auto_modes:
        explicit = next((e for e in endpoints if req.model in (e.model_slug, e.provider_model_id)), None)
        if explicit is None:
            raise NoFeasibleModel(
                f"unknown model {req.model!r}", param="model", code="model_not_found"
            )
        return Decision(explicit, reason="explicit", propensity=1.0,
                        policy_version=policy.version, auto_mode=req.model, fit_id=fit_id)

    if pinned is not None:
        return Decision(pinned, reason="sticky", propensity=1.0,
                        policy_version=policy.version, auto_mode=req.model, fit_id=fit_id)

    # -- 1. CLASSIFY -- local, ~5ms, zero tokens ------------------------------
    # Fail OPEN to a defined default: a classifier outage must degrade, never guess.
    task, conf, difficulty = classify(req)
    if conf < policy.min_conf:
        task, difficulty = "general", 3

    # -- 2. HARD FILTER -------------------------------------------------------
    cands, killed = hard_filter(req, endpoints)
    if not cands:
        raise NoFeasibleModel(
            "no endpoint satisfies this request's constraints",
            extra={
                "context_needed": req.context_needed,
                "eliminated": _elimination_summary(killed),
            },
        )

    # -- 3. SCORE -------------------------------------------------------------
    scored = score(cands, req, policy, cell_of, task, difficulty, now, explore_budget_left)

    # A per-request cost ceiling is a constraint, but it is applied AFTER scoring
    # so the log still shows what the router would have chosen without it.
    if req.max_usd is not None:
        # An unpriced endpoint can never satisfy an explicit spend ceiling: the
        # caller asked for a guarantee we are not in a position to give.
        affordable = [s for s in scored if s.priced and s.usd <= req.max_usd]
        if not affordable:
            raise NoFeasibleModel(
                "no feasible endpoint within max_usd",
                param="max_usd",
                extra={"cheapest_usd": str(min(s.usd for s in scored))},
            )
        scored = affordable

    # -- 3b. TIES -------------------------------------------------------------
    top, tie_axis = break_ties(scored)

    # -- 4. CASCADE -----------------------------------------------------------
    cheap = pick_cascade(scored, top, policy, task)

    chosen = cheap or top
    decision = Decision(
        endpoint=chosen.endpoint,
        reason="cascade" if cheap else chosen.source,
        propensity=policy.propensity_of(chosen, scored),
        candidates=tuple(scored[:8]),
        eliminated=tuple(killed),
        task_type_id=task,
        difficulty=difficulty,
        classifier_conf=conf,
        fit_id=fit_id,
        policy_version=policy.version,
        auto_mode=req.model,
        tie_broken_on=tie_axis,
        escalate_to=top.endpoint if cheap else None,
        verify=policy.verifier_for(task) if cheap else None,
    )
    return decision


def _elimination_summary(killed: Sequence[tuple[Endpoint, str]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, reason in killed:
        out[reason] = out.get(reason, 0) + 1
    return out
