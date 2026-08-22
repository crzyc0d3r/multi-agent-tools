"""The samples_df -> attempt join, and registry reconciliation.

The writer is where P1's evidence either lands correctly or is silently corrupted
in a way no later stage can detect: an infrastructure failure recorded as a wrong
answer is indistinguishable from one afterwards.
"""

from decimal import Decimal as D

import pytest

from switchboard.catalog.registry import FLAG_MAP, reconcile
from switchboard.harness.writer import attribute_row, fingerprint, _usage


def ok_response(text="def f(): pass", **kw):
    r = {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
         "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
    r.update(kw)
    return r


# --- attribution --------------------------------------------------------------


def test_a_transport_error_is_not_read_as_a_score():
    """The row's score is meaningless when it errored. Reading score first would
    record an infrastructure failure as a wrong answer -- unrecoverable later."""
    a = attribute_row({"error": "rate limited", "http_status": 429, "score": 0.0,
                       "error_body": {"error": {"message": "slow down"}}})
    assert a.outcome == "rate_limited" and not a.moves_quality


def test_an_error_with_no_status_never_reached_a_provider_so_it_is_ours():
    a = attribute_row({"error": "connection reset", "score": 0.0})
    assert a.outcome == "harness_error" and not a.counted_at_all


def test_a_clean_row_scores():
    assert attribute_row({"response": ok_response(), "score": 1.0}).outcome == "scored"


def test_a_truncated_row_is_degraded_even_with_a_score_attached():
    """A grader will happily score a truncated answer 0.0. That is not an honest
    fail, and it is not a pass either."""
    r = ok_response()
    r["choices"][0]["finish_reason"] = "length"
    assert attribute_row({"response": r, "score": 0.0}).outcome == "degraded"


# --- usage and provenance ------------------------------------------------------


def test_usage_is_read_from_either_wire_format():
    openai = _usage({"usage": {"prompt_tokens": 10, "completion_tokens": 20,
                               "prompt_tokens_details": {"cached_tokens": 4},
                               "completion_tokens_details": {"reasoning_tokens": 7}}})
    anthropic = _usage({"usage": {"input_tokens": 10, "output_tokens": 20,
                                  "cache_read_input_tokens": 4}})
    assert openai["tok_in"] == anthropic["tok_in"] == 10
    assert openai["tok_cached_in"] == anthropic["tok_cached_in"] == 4
    assert openai["tok_reasoning"] == 7


def test_missing_usage_reports_zeros_rather_than_guessing():
    """Without stream_options.include_usage verified end to end a streamed request
    is uncostable. Imputing a plausible number would hide that."""
    u = _usage({})
    assert u == {"tok_in": 0, "tok_out": 0, "tok_cached_in": 0, "tok_reasoning": 0}


def test_fingerprint_changes_when_the_thing_on_the_other_end_changes():
    """Providers ship silent updates behind stable aliases, so this is the local
    evidence that a score shift is a model change rather than noise."""
    a = fingerprint(ok_response(model="gpt-5.6-luna"))
    b = fingerprint(ok_response(model="gpt-5.7-luna"))
    assert a and b and a != b
    assert fingerprint(ok_response(system_fingerprint="fp_abc")) == "fp_abc"
    assert fingerprint({}) is None


# --- registry reconciliation ---------------------------------------------------


def test_the_registry_fills_gaps_but_never_overrides_a_live_answer():
    """The gateways publish what they will actually serve today; the registry is a
    static snapshot of general capability. A live False is an answer, not a gap."""
    live = {"tools": False}                      # gateway says no
    entry = {"supports_function_calling": True,  # registry says yes
             "supports_vision": True}            # gateway said nothing at all
    r = reconcile(live, entry, live_source="openrouter")

    assert r.filled == {"vision": True}                    # gap filled
    assert r.conflicts == [("tools", False, True)]         # disagreement REPORTED
    assert live["tools"] is False                          # and not overwritten


def test_an_unmatched_model_is_a_clean_no_op():
    r = reconcile({"tools": True}, None, live_source="vercel")
    assert not r.matched and not r.filled and not r.conflicts


def test_registry_prices_are_corroboration_only():
    """A vendored file only changes when someone re-pins it, so it must never be
    the sole basis for a price -- a stale price loses money silently."""
    r = reconcile({}, {"input_cost_per_token": 1e-6, "output_cost_per_token": 5e-6},
                  live_source="openrouter")
    assert r.registry_price["usd_in"] == D("0.000001")


def test_only_flags_the_hard_filter_reads_are_mapped():
    """The registry has 36 supports_* flags; mapping all of them would put columns
    in the endpoint table that nothing consults."""
    mapped = {v for v in FLAG_MAP.values() if v}
    assert mapped <= {"tools", "parallel_tools", "json", "streaming", "vision",
                      "audio", "pdf", "cache", "reasoning_budget"}
