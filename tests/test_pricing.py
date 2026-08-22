"""cost_fn tests -- all four non-flat pricing shapes.

Fixtures are VERBATIM `pricing` objects pulled from the live OpenRouter catalog on
2026-08-21 (GET https://openrouter.ai/api/v1/models), not from the plan's snapshot
table. Where live data and the plan disagree, live data wins and the disagreement
is asserted, so a future re-poll that changes the shape fails loudly here first.
"""

from datetime import datetime, timezone
from decimal import Decimal as D

import pytest

from switchboard.pricing import (
    Price,
    cost_fn,
    estimate_tokens_from_chars,
    resolve_rates,
)

UTC = timezone.utc


def at(hh: int, mm: int = 0) -> datetime:
    return datetime(2026, 8, 21, hh, mm, tzinfo=UTC)


# --- fixtures, live 2026-08-21 -----------------------------------------------

# deepseek/deepseek-v4-flash-vision-exp -- time-of-day, and one window WRAPS midnight.
DEEPSEEK = Price.from_row(
    {
        "usd_in": "0.00000022",
        "usd_out": "0.00000066",
        "usd_cache_read": "0.000000007",
        "overrides": [
            {"utc_start": 1000, "utc_end": 100, "prompt": "0.00000022", "completion": "0.00000066", "input_cache_read": "0.000000007"},
            {"utc_start": 100, "utc_end": 400, "prompt": "0.00000044", "completion": "0.00000132", "input_cache_read": "0.000000014"},
            {"utc_start": 400, "utc_end": 600, "prompt": "0.00000022", "completion": "0.00000066", "input_cache_read": "0.000000007"},
            {"utc_start": 600, "utc_end": 1000, "prompt": "0.00000044", "completion": "0.00000132", "input_cache_read": "0.000000014"},
        ],
    }
)

# x-ai/grok-4.6 -- the 200k cliff.
GROK = Price.from_row(
    {
        "usd_in": "0.000002",
        "usd_out": "0.000006",
        "usd_cache_read": "0.0000005",
        "overrides": [
            {"min_prompt_tokens": 200000, "prompt": "0.000004", "completion": "0.000012", "input_cache_read": "0.000001"}
        ],
    }
)

# qwen/qwen3-max-thinking -- input-length bands.
QWEN = Price.from_row(
    {
        "usd_in": "0.00000078",
        "usd_out": "0.0000039",
        "overrides": [
            {"min_prompt_tokens": 32000, "prompt": "0.00000156", "completion": "0.0000078"},
            {"min_prompt_tokens": 128000, "prompt": "0.00000195", "completion": "0.00000975"},
        ],
    }
)

FLAT = Price.from_row({"usd_in": "0.000005", "usd_out": "0.000025", "usd_cache_read": "0.0000005"})


# --- shape 1: time of day ----------------------------------------------------


def test_deepseek_offpeak_is_exactly_half_of_peak():
    """The plan's claim: peak 01:00-04:00 and 06:00-10:00 UTC, the other 17 hours
    exactly half price. Asserted against the live override table, both legs."""
    peak, _, _ = resolve_rates(DEEPSEEK, 1000, at(2))
    offpeak, _, _ = resolve_rates(DEEPSEEK, 1000, at(5))
    assert offpeak.usd_in * 2 == peak.usd_in
    assert offpeak.usd_out * 2 == peak.usd_out
    assert offpeak.usd_cache_read * 2 == peak.usd_cache_read


@pytest.mark.parametrize(
    "hour,expect_peak",
    [(0, False), (1, True), (3, True), (4, False), (5, False), (6, True), (9, True), (10, False), (23, False)],
)
def test_deepseek_window_boundaries_are_half_open(hour, expect_peak):
    """04:00 must fall OUT of the 0100-0400 window and 10:00 out of 0600-1000.
    A closed upper bound would double-bill the boundary hour every single day."""
    rates, applied, _ = resolve_rates(DEEPSEEK, 1000, at(hour))
    assert (rates.usd_in == D("0.00000044")) is expect_peak
    assert applied and applied[0].startswith("time_of_day:")


def test_wrapping_window_covers_both_sides_of_midnight():
    """utc_start 1000 -> utc_end 100 is 10:00 THROUGH 01:00. A naive
    start <= now < end comparison silently drops the whole evening."""
    for hour in (10, 15, 23, 0):
        rates, _, _ = resolve_rates(DEEPSEEK, 1000, at(hour))
        assert rates.usd_in == D("0.00000022"), f"hour {hour} fell outside the wrapping window"


def test_deferrable_queue_halves_spend_with_no_model_change():
    """The plan's operational claim, priced end to end."""
    peak = cost_fn(DEEPSEEK, prompt_tokens=100_000, output_tokens=2_000, at=at(2))
    off = cost_fn(DEEPSEEK, prompt_tokens=100_000, output_tokens=2_000, at=at(12))
    assert off.usd_total * 2 == peak.usd_total


# --- shape 2/3: bands and cliffs ---------------------------------------------


def test_grok_cliff_reprices_every_token_in_the_request():
    """201k tokens costs 2x per token on ALL of it -- not marginally above 200k.
    The marginal reading understates this request by a factor of ~2."""
    below = cost_fn(GROK, prompt_tokens=199_999, output_tokens=1_000, at=at(12))
    above = cost_fn(GROK, prompt_tokens=200_001, output_tokens=1_000, at=at(12))

    assert not below.cliff_repriced_whole_request
    assert above.cliff_repriced_whole_request
    assert above.usd_input == D("0.000004") * 200_001
    marginal_reading = D("0.000002") * 200_000 + D("0.000004") * 1
    assert above.usd_input > marginal_reading * D("1.9")  # ~2x, not ~1x


def test_cliff_fires_exactly_AT_the_threshold_not_above_it():
    """'reaches 200k', not 'exceeds'. One token of off-by-one here is a 2x
    billing surprise on every long-context request."""
    exact = cost_fn(GROK, prompt_tokens=200_000, output_tokens=10, at=at(12))
    assert exact.cliff_repriced_whole_request
    assert exact.rates.usd_in == D("0.000004")


@pytest.mark.parametrize(
    "prompt_tokens,expected_in",
    [(1_000, "0.00000078"), (31_999, "0.00000078"), (32_000, "0.00000156"),
     (127_999, "0.00000156"), (128_000, "0.00000195"), (900_000, "0.00000195")],
)
def test_qwen_bands_select_the_highest_threshold_reached(prompt_tokens, expected_in):
    rates, _, _ = resolve_rates(QWEN, prompt_tokens, at(12))
    assert rates.usd_in == D(expected_in)


def test_qwen_live_bands_contradict_the_plans_recorded_multipliers():
    """The plan records 1x / 3.3x / 6.7x. Live data on 2026-08-21 says 1x / 2x /
    2.5x. The plan says its price table is a point-in-time snapshot and must be
    re-resolved -- this test is the tripwire that catches the next divergence."""
    base = QWEN.base.usd_in
    b1, _, _ = resolve_rates(QWEN, 32_000, at(12))
    b2, _, _ = resolve_rates(QWEN, 128_000, at(12))
    assert b1.usd_in / base == D(2)
    assert b2.usd_in / base == D("2.5")


def test_band_composes_with_time_of_day_as_a_ratio_not_a_replacement():
    """Synthetic: no live provider ships both shapes at once, but the composition
    has to be defined. Taking the band's absolute rates would silently throw away
    the off-peak discount -- an invisible 2x."""
    both = Price.from_row(
        {
            "usd_in": "0.000001",
            "usd_out": "0.000002",
            "overrides": [
                {"utc_start": 1200, "utc_end": 1300, "prompt": "0.0000005", "completion": "0.000001"},
                {"min_prompt_tokens": 100_000, "prompt": "0.000004", "completion": "0.000008"},
            ],
        }
    )
    rates, applied, cliff = resolve_rates(both, 150_000, at(12, 30))
    assert cliff
    assert [a.split(":")[0] for a in applied] == ["time_of_day", "band"]
    # off-peak halves, band quadruples -> 2x base, and the discount survives.
    assert rates.usd_in == D("0.000002")
    assert rates.usd_out == D("0.000004")


# --- shape 4: tokenizer skew -------------------------------------------------


def test_tokenizer_skew_changes_the_cross_family_cost_comparison():
    """~30% more tokens for the same text on Claude 4.7+. On a headline price that
    is 25% cheaper per token, the skew erases the advantage -- which is the entire
    reason char_to_token is per-endpoint and not a global constant."""
    text_chars = 40_000
    # 20% cheaper per token, but 30% more tokens for the same text.
    skewed = Price.from_row({"usd_in": "0.0000016", "usd_out": "0.000007", "char_to_token": "0.325"})
    plain = Price.from_row({"usd_in": "0.000002", "usd_out": "0.000009", "char_to_token": "0.25"})

    a = cost_fn(skewed, prompt_tokens=estimate_tokens_from_chars(skewed, text_chars), output_tokens=0, at=at(12))
    b = cost_fn(plain, prompt_tokens=estimate_tokens_from_chars(plain, text_chars), output_tokens=0, at=at(12))

    assert skewed.usd_in < plain.usd_in  # cheaper per token
    assert a.usd_total > b.usd_total  # and more expensive per REQUEST
    # Any per-token advantage below ~23% is erased outright by a 1.3x token count.
    assert plain.usd_in / skewed.usd_in < D("1.3")


# --- caching, batch, and their interaction -----------------------------------


def test_cached_tokens_are_a_subset_billed_at_the_cache_rate():
    c = cost_fn(FLAT, prompt_tokens=10_000, cached_input_tokens=8_000, output_tokens=100)
    assert c.usd_input == D("0.000005") * 2_000
    assert c.usd_cache_read == D("0.0000005") * 8_000
    assert c.usd_total == c.usd_input + c.usd_cache_read + c.usd_output


def test_batch_stacks_multiplicatively_with_caching():
    """The plan's single cheapest decision: flat 50%, and it stacks. Skipping the
    Batch API doubles the entire sweep line."""
    kw = dict(prompt_tokens=10_000, cached_input_tokens=8_000, output_tokens=1_000)
    assert cost_fn(FLAT, batch=True, **kw).usd_total * 2 == cost_fn(FLAT, batch=False, **kw).usd_total


def test_missing_cache_rate_falls_back_to_input_rate_not_to_free():
    """A missing published cache rate means 'bills as ordinary input'. Treating it
    as zero understates every cached request, which is most of them."""
    no_cache = Price.from_row({"usd_in": "0.000005", "usd_out": "0.000025"})
    c = cost_fn(no_cache, prompt_tokens=10_000, cached_input_tokens=9_000, output_tokens=0)
    assert c.usd_total == D("0.000005") * 10_000


def test_reasoning_tokens_bill_as_output_when_no_separate_rate():
    """Reasoning output is unbounded and roughly 3x visible output on half the
    fleet. Costing it at zero is how a sweep estimate lands 60% low."""
    c = cost_fn(FLAT, prompt_tokens=100, output_tokens=500, reasoning_tokens=1_500)
    assert c.usd_reasoning == D("0.000025") * 1_500
    assert c.usd_reasoning == c.usd_output * 3


def test_separate_reasoning_rate_is_used_when_published():
    p = Price.from_row({"usd_in": "0.000001", "usd_out": "0.000002", "usd_reasoning": "0.000010"})
    c = cost_fn(p, prompt_tokens=10, output_tokens=10, reasoning_tokens=10)
    assert c.usd_reasoning == D("0.000010") * 10


# --- guards ------------------------------------------------------------------


def test_cached_cannot_exceed_prompt():
    with pytest.raises(ValueError):
        cost_fn(FLAT, prompt_tokens=100, cached_input_tokens=101, output_tokens=1)


@pytest.mark.parametrize("kw", [{"prompt_tokens": -1, "output_tokens": 0}, {"prompt_tokens": 0, "output_tokens": -1}])
def test_negative_token_counts_are_rejected(kw):
    with pytest.raises(ValueError):
        cost_fn(FLAT, **kw)


def test_naive_datetimes_are_rejected_rather_than_silently_localized():
    """astimezone() reads a naive timestamp as LOCAL. On a UTC-6 host that lands on
    the wrong side of DeepSeek's peak boundary for a quarter of the day -- a 2x
    billing error that raises nothing. Time-of-day pricing makes tz-awareness a
    correctness property, so it is enforced instead of assumed."""
    with pytest.raises(ValueError, match="timezone-aware"):
        cost_fn(DEEPSEEK, prompt_tokens=10, output_tokens=10, at=datetime(2026, 8, 21, 2, 0))
    # A flat price has no time-of-day override, but the guard is unconditional --
    # a price that gains an override later must not start silently mis-billing.
    with pytest.raises(ValueError, match="timezone-aware"):
        cost_fn(FLAT, prompt_tokens=10, output_tokens=10, at=datetime(2026, 8, 21, 2, 0))


def test_decimal_all_the_way_down():
    """1e-10 per-token rates times 1e6 tokens: float accumulates visible error and
    the monthly invoice reconciliation is the only thing that would ever catch it."""
    c = cost_fn(DEEPSEEK, prompt_tokens=1_000_000, output_tokens=1_000_000, at=at(12))
    assert isinstance(c.usd_total, D)
    assert c.usd_total == D("0.00000022") * 1_000_000 + D("0.00000066") * 1_000_000
