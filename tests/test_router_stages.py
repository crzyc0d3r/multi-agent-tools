"""The four routing stages, tested offline: no Postgres, no provider key, no spend.

The properties asserted here are the ones the plan calls required rather than
nice-to-have: lane is a feasibility constraint, an under-sampled cell may not win,
overlapping intervals are a tie, and cold start falls through to the static tier
table rather than to a fabricated score.
"""

from datetime import datetime, timezone
from decimal import Decimal as D

import pytest

from switchboard.pricing import Price
from switchboard.router.errors import NoFeasibleModel
from switchboard.router.policy import Policy, Weights
from switchboard.router.stages import (
    break_ties,
    ci_overlaps,
    hard_filter,
    route,
    score,
)
from switchboard.router.types import Caps, Cell, Endpoint, RequestFeatures

NOW = datetime(2026, 8, 21, 12, 0, tzinfo=timezone.utc)

FULL_CAPS = Caps(tools=True, parallel_tools=True, json=True, strict_schema=True,
                 vision=True, audio=True, pdf=True, streaming=True, cache=True)


def ep(id_, tier="mid", *, lane="normalized", ctx=200_000, caps=FULL_CAPS,
       usd_in="0.000002", usd_out="0.000006", circuit="closed", zdr=True,
       provider="p", family="f", covered=False, wire="openai_chat"):
    return Endpoint(
        id=id_, model_slug=f"m{id_}", family=family, tier=tier, provider=provider,
        provider_model_id=f"m{id_}", api_path="/v1/chat/completions", wire=wire,
        lane=lane, ctx_in=ctx, max_out=8192, caps=caps, zdr=zdr, circuit=circuit,
        covered_model=covered,
        price=Price.from_row({"usd_in": usd_in, "usd_out": usd_out}),
    )


def cell(eid, *, n=200, q=0.8, lo=None, hi=None, p95=1000, refusal=0.0, schema_ok=1.0):
    return Cell(
        endpoint_id=eid, task_type_id="code_gen", difficulty=3, n_scored=n,
        quality=q, quality_raw=q,
        quality_lo=q - 0.05 if lo is None else lo,
        quality_hi=q + 0.05 if hi is None else hi,
        p95_latency_ms=p95, refusal_rate=refusal, schema_ok_rate=schema_ok,
    )


def lookup(cells):
    by_id = {c.endpoint_id: c for c in cells}
    return lambda eid, task, diff: by_id.get(eid)


def always(task="code_gen", conf=0.9, diff=3):
    return lambda req: (task, conf, diff)


def req(**kw):
    base = dict(session_id="s1", model="auto", prompt_tokens=1_000, max_tokens=500)
    base.update(kw)
    return RequestFeatures(**base)


# --- stage 2: hard filter ----------------------------------------------------


def test_lane_is_a_feasibility_constraint_not_a_preference():
    """The section 2 lane contract. A caller on OpenAI shape routed down Lane B
    receives named SSE events, usage split across message_start/message_delta, and
    stop_reason values with no OpenAI equivalent -- bytes it cannot parse. So a
    passthrough-only endpoint must be ELIMINATED, never merely ranked lower."""
    endpoints = [ep(1, lane="normalized"), ep(2, lane="passthrough")]

    cands, killed = hard_filter(req(accepts_anthropic=False), endpoints)
    assert [e.id for e in cands] == [1]
    assert (2, "lane") in [(e.id, why) for e, why in killed]

    cands, _ = hard_filter(req(accepts_anthropic=True), endpoints)
    assert {e.id for e in cands} == {1, 2}


def test_lane_elimination_survives_scoring_it_is_never_ranked():
    """The failure this prevents: a passthrough endpoint winning on quality and
    the incompatibility being discovered at dispatch, after the bytes are moving."""
    endpoints = [ep(1, "cheap", lane="normalized"), ep(2, "frontier", lane="passthrough")]
    cells = [cell(1, q=0.5), cell(2, q=0.99)]
    d = route(req(model="auto:quality"), endpoints, Policy(), lookup(cells), always(), now=NOW)
    assert d.endpoint.id == 1
    assert all(s.endpoint.lane == "normalized" for s in d.candidates)


@pytest.mark.parametrize(
    "kw,expect",
    [
        ({"tools": True}, "tools"),
        ({"schema": True}, "schema"),
        ({"strict_schema": True}, "strict_schema"),
        ({"images": True}, "vision"),
        ({"pdf": True}, "pdf"),
        ({"zdr": True}, "zdr"),
    ],
)
def test_each_capability_gap_eliminates_with_its_own_reason(kw, expect):
    """'No model available' is unactionable. WHICH constraint killed each
    candidate is the counterfactual half of the log nobody keeps."""
    bare = ep(1, caps=Caps(), zdr=False)
    _, killed = hard_filter(req(**kw), [bare])
    assert killed == [(bare, expect)]


def test_context_is_prompt_plus_max_tokens_not_prompt_alone():
    """An endpoint that fits the prompt but not the completion 400s at dispatch."""
    e = ep(1, ctx=1_200)
    cands, killed = hard_filter(req(prompt_tokens=1_000, max_tokens=500), [e])
    assert not cands and killed[0][1] == "context"
    cands, _ = hard_filter(req(prompt_tokens=1_000, max_tokens=100), [e])
    assert len(cands) == 1


def test_open_circuit_removes_a_quarantined_endpoint():
    """Section 7's only routing hook: the state machine writes endpoint.circuit,
    and the hard filter is where it takes effect."""
    _, killed = hard_filter(req(), [ep(1, circuit="open")])
    assert killed[0][1] == "circuit"


def test_covered_model_cannot_serve_a_zdr_request():
    """Door 5: Fable 5 and Mythos 5 mandate 30-day retention, ZDR is unavailable,
    and a non-conforming org gets a 400. Eliminate it here, not at dispatch."""
    _, killed = hard_filter(req(zdr=True), [ep(1, zdr=True, covered=True)])
    assert killed[0][1] == "covered_model_no_zdr"


def test_no_feasible_model_reports_which_constraints_did_it():
    with pytest.raises(NoFeasibleModel) as ei:
        route(req(prompt_tokens=900_000), [ep(1, ctx=200_000)], Policy(), lookup([]), always(), now=NOW)
    assert ei.value.extra["eliminated"] == {"context": 1}
    assert ei.value.status_code == 400  # the request is impossible, not the service down


# --- stage 3: score ----------------------------------------------------------


def test_under_sampled_cell_cannot_win_the_winners_curse_gate():
    """Argmax over under-sampled cells systematically selects whichever model got
    lucky, making the router WORSE THAN RANDOM on the tail. A cell below min_n is
    scored off the static tier table instead -- it is not merely penalised."""
    endpoints = [ep(1, "cheap"), ep(2, "frontier")]
    lucky = cell(1, n=5, q=0.99)  # 5 items, "perfect" -- noise
    solid = cell(2, n=500, q=0.85)
    out = score(endpoints, req(), Policy(min_n=30), lookup([lucky, solid]), "code_gen", 3, NOW)
    by_id = {s.endpoint.id: s for s in out}
    assert by_id[1].source == "static_tier" and by_id[1].cell is None
    assert by_id[2].source == "index"
    assert out[0].endpoint.id == 2


def test_cold_start_uses_the_static_tier_table_as_the_primary_path():
    """With a completely empty index the router must still route sanely -- that is
    what makes the product shippable before any sweep has finished."""
    endpoints = [ep(1, "cheap"), ep(2, "frontier"), ep(3, "mid")]
    d = route(req(model="auto:quality"), endpoints, Policy(), lookup([]), always(), now=NOW)
    assert d.reason == "static_tier"
    assert d.endpoint.tier == "frontier"
    assert all(s.cell is None for s in d.candidates)


def test_index_overrides_static_tier_only_where_n_clears_the_gate():
    """A measured cheap endpoint beats an unmeasured frontier one, which is the
    entire premise of measuring."""
    endpoints = [ep(1, "cheap"), ep(2, "frontier")]
    out = score(endpoints, req(), Policy(min_n=30), lookup([cell(1, n=400, q=0.95)]),
                "code_gen", 3, NOW)
    assert out[0].endpoint.id == 1 and out[0].source == "index"


def test_zero_variance_axis_does_not_decide():
    """When every candidate costs the same, cost must contribute nothing rather
    than dividing by a zero standard deviation."""
    endpoints = [ep(1, usd_in="0.000002"), ep(2, usd_in="0.000002")]
    out = score(endpoints, req(), Policy(), lookup([cell(1, q=0.9), cell(2, q=0.7)]),
                "code_gen", 3, NOW)
    assert out[0].endpoint.id == 1  # decided on quality, and nothing blew up


def test_cost_weight_actually_moves_the_choice_between_auto_modes():
    endpoints = [ep(1, "cheap", usd_in="0.0000002", usd_out="0.0000006"),
                 ep(2, "frontier", usd_in="0.00001", usd_out="0.00005")]
    cells = [cell(1, q=0.72, lo=0.70, hi=0.74), cell(2, q=0.90, lo=0.88, hi=0.92)]
    quality = route(req(model="auto:quality"), endpoints, Policy(), lookup(cells), always(), now=NOW)
    cheap = route(req(model="auto:cheap"), endpoints, Policy(), lookup(cells), always(), now=NOW)
    assert quality.endpoint.id == 2
    assert cheap.endpoint.id == 1


def test_risk_term_penalises_refusals_and_schema_failures():
    """A model that refuses 30% of the time and emits invalid schema 40% of the
    time is not a 0.90 model in production, whatever the graded cell says.

    All four axes are z-scored, so this is a genuine trade rather than a raw
    penalty bolted onto three normalized terms: a 2pp quality edge does not
    survive a refusal rate that size once both are measured in sigma."""
    endpoints = [ep(1), ep(2), ep(3, "cheap")]
    cells = [cell(1, q=0.90, lo=0.89, hi=0.91, refusal=0.30, schema_ok=0.60),
             cell(2, q=0.88, lo=0.87, hi=0.89),
             cell(3, q=0.60, lo=0.59, hi=0.61)]
    out = score(endpoints, req(), Policy(), lookup(cells), "code_gen", 3, NOW)
    assert out[0].endpoint.id == 2  # marginally worse quality, far more reliable

    # With the risk weight zeroed the raw quality ordering returns, which proves
    # it was the risk term and not some other axis doing the work.
    no_risk = Policy(weights={"auto": Weights(1.0, 0.0, 0.0, 0.0)})
    out2 = score(endpoints, req(), no_risk, lookup(cells), "code_gen", 3, NOW)
    assert out2[0].endpoint.id == 1


def test_an_unmeasured_cell_is_not_scored_as_flawless():
    """Cold candidates carry a risk PRIOR. Scoring "no evidence of refusals" as
    "no refusals" hands every brand-new endpoint a free reliability win."""
    endpoints = [ep(1), ep(2)]
    measured_clean = [cell(1, q=0.78, refusal=0.0, schema_ok=1.0)]
    out = score(endpoints, req(), Policy(cold_risk_prior=0.05), lookup(measured_clean),
                "code_gen", 3, NOW)
    by_id = {s.endpoint.id: s for s in out}
    assert by_id[2].source == "static_tier"
    # Same tier and same price, but the measured-clean endpoint is not penalised
    # relative to the unmeasured one.
    assert by_id[1].utility > by_id[2].utility


# --- stage 3b: ties ----------------------------------------------------------


def test_overlapping_intervals_are_a_tie_and_fall_through_to_cost():
    """At realistic cell sizes the top models are statistically indistinguishable.
    Treating an overlap as a real gap is how a router thrashes on noise; treating
    it as a tie is what turns the statistical limit into the cost saving."""
    endpoints = [ep(1, usd_in="0.00001", usd_out="0.00005"),
                 ep(2, usd_in="0.0000002", usd_out="0.0000006")]
    cells = [cell(1, q=0.847, lo=0.80, hi=0.89), cell(2, q=0.822, lo=0.78, hi=0.87)]
    out = score(endpoints, req(), Policy(), lookup(cells), "code_gen", 3, NOW)
    chosen, axis = break_ties(out)
    assert chosen.endpoint.id == 2
    assert axis == "cost"


def test_a_real_gap_is_not_treated_as_a_tie():
    endpoints = [ep(1, usd_in="0.00001"), ep(2, usd_in="0.0000002")]
    cells = [cell(1, q=0.95, lo=0.93, hi=0.97), cell(2, q=0.60, lo=0.57, hi=0.63)]
    out = score(endpoints, req(model="auto:quality"), Policy(), lookup(cells), "code_gen", 3, NOW)
    chosen, axis = break_ties(out)
    assert chosen.endpoint.id == 1 and axis is None


def test_a_cold_cell_never_ties_with_a_measured_one():
    """A tie claimed from an ABSENCE of evidence is the winner's curse wearing a
    different hat."""
    assert not ci_overlaps(None, cell(1))
    assert not ci_overlaps(cell(1), None)


def test_tie_falls_to_latency_when_cost_is_identical():
    endpoints = [ep(1), ep(2)]
    cells = [cell(1, q=0.85, lo=0.80, hi=0.90, p95=5_000),
             cell(2, q=0.84, lo=0.79, hi=0.89, p95=400)]
    out = score(endpoints, req(), Policy(), lookup(cells), "code_gen", 3, NOW)
    chosen, axis = break_ties(out)
    assert chosen.endpoint.id == 2 and axis == "latency"


# --- stage 0 and 4, and the counterfactual log -------------------------------


def test_explicit_model_bypasses_every_stage():
    d = route(req(model="m2"), [ep(1), ep(2)], Policy(), lookup([]), always(), now=NOW)
    assert d.reason == "explicit" and d.endpoint.id == 2 and d.propensity == 1.0


def test_unknown_explicit_model_is_a_400_not_a_silent_substitution():
    with pytest.raises(NoFeasibleModel) as ei:
        route(req(model="gpt-does-not-exist"), [ep(1)], Policy(), lookup([]), always(), now=NOW)
    assert ei.value.param == "model" and ei.value.code == "model_not_found"


def test_session_stickiness_wins_over_a_fresh_decision():
    """Switching models on turn two throws away the prompt cache and re-pays full
    input price, which can make the 'cheaper' model more expensive in aggregate."""
    pin = ep(2, "frontier")
    d = route(req(model="auto:cheap"), [ep(1, "cheap"), pin], Policy(), lookup([]), always(),
              pinned=pin, now=NOW)
    assert d.reason == "sticky" and d.endpoint.id == 2


def test_classifier_fails_open_to_general_rather_than_guessing():
    d = route(req(), [ep(1)], Policy(min_conf=0.8), lookup([]), always(conf=0.2), now=NOW)
    assert d.task_type_id == "general" and d.difficulty == 3
    assert d.classifier_conf == 0.2  # the low confidence is still logged


def test_cascade_only_fires_on_a_task_with_a_deterministic_verifier():
    """Never cascade on an LLM judge -- that puts a judge back on the hot path."""
    endpoints = [ep(1, "cheap", usd_in="0.0000002", usd_out="0.0000006"), ep(2, "frontier")]
    cells = [cell(1, q=0.80, lo=0.78, hi=0.82), cell(2, q=0.95, lo=0.93, hi=0.97)]
    pol = Policy(cascade=True, floors={"code_gen": 0.75, "long_summarize": 0.75})

    d = route(req(model="auto:quality"), endpoints, pol, lookup(cells), always("code_gen"), now=NOW)
    assert d.reason == "cascade" and d.endpoint.id == 1
    assert d.escalate_to.id == 2 and d.verify == "run_unit_tests"

    judged = [Cell(**{**c.__dict__, "task_type_id": "long_summarize"}) for c in cells]
    d2 = route(req(model="auto:quality"), endpoints, pol, lookup(judged),
               always("long_summarize"), now=NOW)
    assert d2.reason != "cascade" and d2.verify is None


def test_cascade_will_not_pick_a_candidate_below_the_quality_floor():
    endpoints = [ep(1, "cheap", usd_in="0.0000002"), ep(2, "frontier")]
    cells = [cell(1, q=0.40, lo=0.38, hi=0.42), cell(2, q=0.95, lo=0.93, hi=0.97)]
    pol = Policy(cascade=True, floors={"code_gen": 0.75})
    d = route(req(model="auto:quality"), endpoints, pol, lookup(cells), always(), now=NOW)
    assert d.reason != "cascade" and d.endpoint.id == 2


def test_every_decision_carries_the_counterfactual_payload():
    """Door 1. These cannot be backfilled: without them, every future policy change
    needs a fresh live A/B costing real money and weeks of traffic."""
    endpoints = [ep(1), ep(2), ep(3, ctx=10), ep(4, lane="passthrough")]
    d = route(req(), endpoints, Policy(), lookup([cell(1), cell(2)]), always(), now=NOW)

    assert 0 < d.propensity <= 1.0
    assert d.policy_version == "v1"
    assert d.task_type_id == "code_gen" and d.difficulty == 3
    assert {why for _, why in d.eliminated} == {"context", "lane"}
    assert len(d.candidates) >= 2
    assert all(s.usd >= 0 for s in d.candidates)


def test_deterministic_argmax_records_propensity_1_not_a_fabricated_softmax():
    """An off-policy estimator fed invented propensities returns a CONFIDENT wrong
    answer rather than a wide one."""
    d = route(req(model="auto:quality"), [ep(1, "cheap"), ep(2, "frontier")], Policy(),
              lookup([]), always(), now=NOW)
    assert d.propensity == 1.0


def test_max_usd_is_a_ceiling_not_a_preference():
    endpoints = [ep(1, "frontier", usd_in="0.001", usd_out="0.005"),
                 ep(2, "cheap", usd_in="0.0000002", usd_out="0.0000006")]
    d = route(req(model="auto:quality", max_usd=D("0.01")), endpoints, Policy(),
              lookup([]), always(), now=NOW)
    assert d.endpoint.id == 2

    with pytest.raises(NoFeasibleModel) as ei:
        route(req(model="auto:quality", max_usd=D("0.0000000001")), endpoints, Policy(),
              lookup([]), always(), now=NOW)
    assert ei.value.param == "max_usd"


def test_allowed_providers_is_enforced_as_a_constraint():
    endpoints = [ep(1, provider="anthropic"), ep(2, provider="openai")]
    d = route(req(allowed_providers=("openai",)), endpoints, Policy(), lookup([]), always(), now=NOW)
    assert d.endpoint.provider == "openai"
    assert [why for _, why in d.eliminated] == ["provider_not_allowed"]


# --- unpriced endpoints -------------------------------------------------------


def test_an_unpriced_endpoint_is_scored_as_expensive_not_free():
    """Found by running it: `auto:cheap` picked o3-pro, a frontier model, for a
    classify_route request. 624 of 658 catalog endpoints had no CONFIRMED price,
    estimate_usd returned 0 for all of them, and "free" beat every real price.

    An unknown price is not a low price. The failure is asymmetric: assuming free
    routes cost-sensitive traffic straight at the dearest model in the catalog,
    while assuming dear only forgoes one we could not price anyway.
    """
    priced_cheap = ep(1, "cheap", usd_in="0.0000002", usd_out="0.0000006")
    unpriced_frontier = Endpoint(**{**ep(2, "frontier").__dict__, "price": None})

    out = score([priced_cheap, unpriced_frontier], req(model="auto:cheap"), Policy(),
                lookup([]), "classify_route", 2, NOW)
    by_id = {s.endpoint.id: s for s in out}

    assert by_id[2].priced is False
    assert by_id[1].priced is True
    assert by_id[2].usd > by_id[1].usd          # unknown ranks as dearer, not free
    assert out[0].endpoint.id == 1              # and auto:cheap picks the cheap one


def test_an_unpriced_endpoint_can_never_satisfy_an_explicit_spend_ceiling():
    """max_usd is a guarantee. An endpoint we cannot price is one we cannot make
    that guarantee about, whatever its worst-case stand-in happens to be."""
    unpriced = Endpoint(**{**ep(1, "cheap").__dict__, "price": None})
    with pytest.raises(NoFeasibleModel) as ei:
        route(req(max_usd=D("100")), [unpriced], Policy(), lookup([]), always(), now=NOW)
    assert ei.value.param == "max_usd"


def test_an_all_unpriced_candidate_set_still_routes():
    """Degrade, never fail: with nothing priced there is no cost signal at all, so
    quality and latency decide and the request is still served."""
    a = Endpoint(**{**ep(1, "cheap").__dict__, "price": None})
    b = Endpoint(**{**ep(2, "frontier").__dict__, "price": None})
    d = route(req(model="auto:quality"), [a, b], Policy(), lookup([]), always(), now=NOW)
    assert d.endpoint.tier == "frontier"
    assert all(not s.priced for s in d.candidates)
