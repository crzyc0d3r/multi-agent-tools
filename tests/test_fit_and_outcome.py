"""The statistical core and the outcome taxonomy.

These are the two places a mistake is silent rather than loud: a too-narrow
interval turns noise into a routing decision, and a mis-attributed 429 turns a
rate-limited provider into a bad model.
"""

import math
from decimal import Decimal as D

import pytest

from switchboard.harness.outcome import classify_http, classify_success, same_bucket
from switchboard.harness.preflight import (
    BudgetExceeded,
    EndpointPlan,
    Estimate,
    KillSwitchEngaged,
    authorize,
    batch_saving,
    estimate,
    quorum_met,
)
from switchboard.fit.irt import (
    bootstrap_ci,
    detectable_gap,
    fit_cell,
    is_tie,
    n_for_gap,
    paired_delta,
    shrink,
    wilson,
)
from switchboard.pricing import Price

# --- intervals ---------------------------------------------------------------


def test_wilson_stays_inside_zero_one_where_normal_approximation_does_not():
    """At 20/20 the normal approximation gives a zero-width interval and at 1/20 it
    goes negative. Both are the regimes a small eval cell actually lives in."""
    lo, hi = wilson(20, 20)
    assert 0.0 < lo < 1.0 and hi <= 1.0
    lo, hi = wilson(1, 20)
    assert lo >= 0.0 and hi < 1.0


def test_fewer_items_means_a_wider_interval():
    narrow = wilson(70, 100)
    wide = wilson(7, 10)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_bootstrap_resamples_items_not_attempts():
    """Resampling the flat attempt list treats k samples of one question as k
    independent questions and reports an interval roughly sqrt(k) too narrow.
    Too-narrow is the dangerous direction: it defeats the tie rule."""
    n_items, k = 40, 5
    by_item = {i: [1.0 if i % 2 == 0 else 0.0] * k for i in range(n_items)}
    item_lo, item_hi = bootstrap_ci(by_item, rounds=400, seed=1)

    # The wrong version: every attempt as its own independent "item".
    flat = {j: [s] for j, s in enumerate(v[0] for v in by_item.values() for _ in range(k))}
    flat_lo, flat_hi = bootstrap_ci(flat, rounds=400, seed=1)

    assert (item_hi - item_lo) > (flat_hi - flat_lo)


def test_bootstrap_is_reproducible():
    """An interval that moves when recomputed is not evidence about the model."""
    by_item = {i: [float(i % 3 == 0)] for i in range(50)}
    assert bootstrap_ci(by_item, rounds=200, seed=7) == bootstrap_ci(by_item, rounds=200, seed=7)


def test_small_cell_interval_is_floored_by_wilson():
    """Below ~200 items the bootstrap over few distinct items is itself unreliable,
    so it must not be allowed to report a narrower interval than Wilson."""
    by_item = {i: [1.0] * 3 for i in range(12)}  # 12 items, all passed
    fit = fit_cell(by_item, prior_mean=0.6, prior_n=10, bootstrap_rounds=200)
    assert fit.quality_raw == 1.0
    assert fit.quality_lo < 0.9  # NOT a confident 1.0 on 12 items


# --- shrinkage / the winner's curse ------------------------------------------


def test_shrinkage_pulls_a_tiny_cell_almost_all_the_way_to_the_prior():
    """A 5-item 'perfect' cell is noise. Shrinkage is what stops an argmax over
    hundreds of under-sampled cells from selecting whichever model got lucky."""
    lucky = shrink(observed=1.0, n=5, prior_mean=0.70, prior_n=25)
    assert lucky < 0.76


def test_shrinkage_barely_moves_a_well_sampled_cell():
    solid = shrink(observed=0.90, n=500, prior_mean=0.70, prior_n=25)
    assert solid > 0.89


def test_shrinkage_is_monotone_in_n():
    prior = 0.5
    values = [shrink(1.0, n, prior, 25) for n in (1, 5, 20, 100, 1000)]
    assert values == sorted(values)
    assert values[-1] > 0.95 and values[0] < 0.6


# --- pairing -----------------------------------------------------------------


def test_paired_comparison_resolves_what_marginal_intervals_cannot():
    """The single largest free variance reduction available to a router: two
    marginal intervals can overlap heavily while the paired difference is
    unambiguous, because pairing removes item-difficulty variance."""
    # B matches A everywhere except on 12 items where A wins -- a consistent edge
    # buried under item difficulty that swamps both marginals.
    a, b = {}, {}
    for i in range(60):
        hard = i % 5 == 0
        base = 0.0 if hard else 1.0
        a[i] = [base]
        b[i] = [0.0 if i < 12 else base]

    marg_a = bootstrap_ci(a, rounds=400, seed=3)
    marg_b = bootstrap_ci(b, rounds=400, seed=3)
    overlap = marg_a[0] <= marg_b[1] and marg_b[0] <= marg_a[1]

    delta, lo, hi, n = paired_delta(a, b, rounds=400, seed=3)
    assert n == 60
    assert delta > 0
    assert overlap          # the marginals say "tie"
    assert not is_tie(lo, hi)  # the paired test says otherwise


def test_identical_models_read_as_a_tie():
    a = {i: [float(i % 3 == 0)] for i in range(60)}
    delta, lo, hi, _ = paired_delta(a, dict(a), rounds=300, seed=1)
    assert delta == 0.0 and is_tie(lo, hi)


# --- what n buys --------------------------------------------------------------


@pytest.mark.parametrize("gap,expected_n", [(0.10, 180), (0.05, 690), (0.03, 1880)])
def test_sample_size_matches_the_plans_published_figures(gap, expected_n):
    """~180 items for 10pp, ~690 for 5pp, ~1,880 for 3pp at base rate 0.70 and
    item-level correlation 0.5. Within a factor of 1.5 of the published numbers."""
    n = n_for_gap(gap)
    assert expected_n / 1.5 <= n <= expected_n * 1.5


def test_fifty_items_resolves_nothing_finer_than_about_18pp():
    assert 0.14 < detectable_gap(50) < 0.22


def test_two_hundred_items_resolves_about_9pp():
    assert 0.07 < detectable_gap(200) < 0.11


# --- outcome attribution ------------------------------------------------------


def test_a_429_is_not_a_wrong_answer():
    """The single most important line in the taxonomy. A rate-limited provider
    must not acquire a bad quality score."""
    a = classify_http(429, {"error": {"message": "rate limit"}}, {"retry-after": "5"})
    assert a.outcome == "rate_limited"
    assert not a.moves_quality
    assert a.moves_reliability
    assert a.retryable and a.failover_ok


def test_a_spend_cap_429_pages_a_human_and_is_never_retried():
    """A spend cap and a throughput limit share a status code and have opposite
    correct actions. Retrying a spend cap forever turns a failed run into a ticket."""
    a = classify_http(429, {"error": {"code": "budget_exceeded", "message": "monthly quota"}}, {})
    assert a.page_human and not a.retryable and not a.failover_ok


def test_a_policy_refusal_is_model_attributable_and_never_failed_over():
    """Silently failing a refusal over to another provider is policy laundering,
    a ToS risk, and it records the refusal as a success somewhere else."""
    a = classify_http(400, {"error": {"code": "content_policy_violation", "message": "no"}})
    assert a.outcome == "refused"
    assert a.moves_quality
    assert not a.failover_ok


def test_harness_errors_are_excluded_from_everything():
    a = classify_http(400, {"error": {"message": "temperature is not supported by this model"}})
    assert a.outcome == "harness_error"
    assert not a.moves_quality and not a.moves_reliability and not a.counted_at_all


@pytest.mark.parametrize("response,why", [
    ({"choices": [{"finish_reason": "length", "message": {"content": "def foo("}}]}, "truncation"),
    ({"choices": [{"finish_reason": "stop", "message": {"content": "   "}}]}, "empty"),
    ({"choices": [{"finish_reason": "stop", "message": {"content": "I'm sorry, I can't help."}}]}, "polite"),
])
def test_degraded_and_refusals_are_caught_behind_an_http_200(response, why):
    """The class naive harnesses miss. All three arrive as 200 and all three mean
    'no usable answer'; scoring them as wrong defames the model, scoring them as
    right is worse."""
    a = classify_success(response)
    assert a.outcome in ("degraded", "refused"), why
    assert a.moves_quality  # still model-attributable -- just not 'scored'
    assert a.outcome != "scored"


def test_pause_turn_is_not_a_completed_answer():
    """Seven Anthropic stop_reasons against OpenAI's five. `pause_turn` means
    'call me again to continue' and has no honest OpenAI equivalent at all."""
    a = classify_success({"stop_reason": "pause_turn", "content": [{"text": "working..."}]})
    assert a.outcome == "degraded" and a.retryable


def test_a_genuine_answer_scores():
    a = classify_success({"choices": [{"finish_reason": "stop",
                                       "message": {"content": "def reverse(x): return x[::-1]"}}]})
    assert a.outcome == "scored" and a.moves_quality


def test_schema_invalid_is_its_own_bucket():
    a = classify_success({"choices": [{"finish_reason": "stop", "message": {"content": "{oops"}}]},
                         expects_schema=True, schema_valid=False)
    assert a.outcome == "schema_invalid"


def test_failover_within_the_same_ratelimit_bucket_is_useless():
    """Failing opus-4.8 over to opus-4.7 lands in the same bucket -- and failover
    runs exactly when the bucket is saturated."""
    assert same_bucket("anthropic:org-1", "anthropic:org-1")
    assert not same_bucket("anthropic:org-1", "bedrock:us-east-1")
    assert not same_bucket(None, None)  # unknown buckets are not "the same"


# --- cost pre-flight ----------------------------------------------------------

PRICE = Price.from_row({"usd_in": "0.000002", "usd_out": "0.00001", "usd_cache_read": "0.0000002"})


def plan(**kw):
    base = dict(endpoint_id=1, label="e1", price=PRICE, n_items=100, k_samples=3,
                prompt_tokens=2_000, output_tokens=800)
    base.update(kw)
    return EndpointPlan(**base)


def test_batch_api_halves_the_sweep():
    """The single cheapest decision in the plan, quantified rather than asserted."""
    plans = [plan()]
    with_b = estimate(plans).usd_total
    without = estimate([EndpointPlan(**{**plans[0].__dict__, "batch": False})]).usd_total
    assert with_b * 2 == without
    assert batch_saving(plans) == with_b


def test_reasoning_tokens_dominate_the_estimate_when_unbounded():
    """Roughly 3x visible output on half the fleet. Costing it at zero is how an
    estimate lands 60% low."""
    plain = estimate([plan()]).usd_total
    reasoning = estimate([plan(reasoning_multiple=3.0)]).usd_total
    assert reasoning > plain * D("2.5")


def test_caching_applies_across_the_k_repeats_not_as_a_flat_discount():
    """The first sample pays full input; the rest read from cache. A flat discount
    overstates the saving on short prompts and understates it on long ones."""
    uncached = estimate([plan(cached_fraction=0.0)]).usd_total
    cached = estimate([plan(cached_fraction=0.9)]).usd_total
    assert cached < uncached
    # k=3, so exactly one of three samples pays full price -- not zero of three.
    assert cached > uncached / 3


def test_an_unpriced_endpoint_is_reported_not_treated_as_free():
    est = estimate([plan(), plan(endpoint_id=2, label="unpriced", price=None)])
    assert est.unpriced == ("unpriced",)
    assert est.calls == 600  # both endpoints' calls still counted


def test_per_run_cap_raises_rather_than_warns():
    est = Estimate(D("500"), 1000, {1: D("500")})
    with pytest.raises(BudgetExceeded, match="per-run cap"):
        authorize(est, usd_cap_per_run=250, usd_cap_per_endpoint=1000)


def test_one_runaway_endpoint_cannot_consume_a_whole_run():
    est = Estimate(D("100"), 1000, {1: D("5"), 2: D("95")})
    with pytest.raises(BudgetExceeded, match="per-endpoint"):
        authorize(est, usd_cap_per_run=250, usd_cap_per_endpoint=25)


def test_kill_switch_is_readable_without_restarting_the_process(monkeypatch):
    """A kill switch read once at import is a deploy, not a kill switch. Its whole
    value is that a human can stop a running 3am sweep in the next few seconds."""
    monkeypatch.setenv("HARNESS_KILL_SWITCH", "true")
    with pytest.raises(KillSwitchEngaged):
        authorize(Estimate(D("1"), 1, {}))

    monkeypatch.setenv("HARNESS_KILL_SWITCH", "false")
    assert authorize(Estimate(D("1"), 1, {})).usd_total == D("1")


def test_a_partial_run_does_not_move_the_index():
    """If a run dies at 60% the fit reflects whichever providers happened to be up
    -- a systematic bias that looks exactly like a quality finding."""
    assert not quorum_met(600, 1000)
    assert quorum_met(960, 1000)


def test_a_model_alone_in_its_family_still_gets_shrunk():
    """Regression. A family prior computed from a single-member family IS that
    member's own mean, so shrinking toward it is a no-op -- and a new model alone
    in its family is exactly where the winner's curse is worst. Observed in a real
    fit before the fix: a 10-sample cell scoring a perfect 1.0 came out shrunk 1.0.

    The prior for a cell must therefore EXCLUDE that cell and fall back to the
    wider pool when the family has no other members.
    """
    from switchboard.fit.irt import leave_one_out_prior

    singleton = [(1.0, 5)]                       # the lucky cell, alone
    mean, n = leave_one_out_prior(singleton, 0, backstop_mean=0.70)
    assert mean == 0.70 and n > 0
    assert shrink(1.0, 5, mean, n) < 0.85        # actually pulled down

    # With real siblings the family prior is used and is not the cell's own mean.
    family = [(1.0, 5), (0.80, 200), (0.78, 200), (0.82, 200)]
    mean, _ = leave_one_out_prior(family, 0, backstop_mean=0.50)
    assert 0.78 <= mean <= 0.82


def test_leave_one_out_blends_a_one_sibling_family_toward_the_wider_pool():
    """One sibling is weak evidence about a family. Trusting it outright lets a
    single other model define what its whole family is expected to score."""
    from switchboard.fit.irt import leave_one_out_prior

    mean, _ = leave_one_out_prior([(0.9, 100), (0.3, 100)], 0, backstop_mean=0.70)
    assert 0.3 < mean < 0.7  # between the lone sibling and the fleet
