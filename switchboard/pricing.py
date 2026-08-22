"""cost_fn -- cost is a FUNCTION, not a constant (plan section 5).

A router that caches one $/token figure per model will be wrong, sometimes by a
lot, because at least four non-flat pricing structures are live right now:

  1. Time-of-day     DeepSeek peak 01:00-04:00 and 06:00-10:00 UTC; the other
                     17 hours are exactly half price.
  2. Input-length    Qwen tiers by total input length.
     bands
  3. Cliffs          On xAI a request whose prompt REACHES 200k is billed at the
                     higher rate for EVERY token in the request -- not marginally.
  4. Tokenizer skew  Claude 4.7+ produce ~30% more tokens for the same text, so
                     cross-family comparison on character counts is wrong by that
                     much. Handled by `char_to_token`, never inside a rate.

Wire shapes here were verified against the LIVE OpenRouter catalog on 2026-08-21
rather than taken from the plan's snapshot table -- which the plan itself says
twice to re-resolve. Two override shapes exist in the wild:

    time-of-day  {"utc_start": 1000, "utc_end": 100, "prompt": "...", ...}
    length band  {"min_prompt_tokens": 200000, "prompt": "...", ...}

`utc_start`/`utc_end` are HHMM integers (1000 == 10:00 UTC) and a window MAY WRAP
past midnight (utc_start 1000 -> utc_end 100 is 10:00 through 01:00).

NOTE, against the plan's text: live data gives qwen3-max-thinking bands of
1x / 2x / 2.5x, not the 1x / 3.3x / 6.7x the plan recorded. The plan's price
table is a point-in-time snapshot; this module reads rates from the database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Iterable, Sequence

D = Decimal


def _d(x: Any) -> Decimal:
    """Money is Decimal. Per-token rates run to 1e-10 and float sums drift."""
    if isinstance(x, Decimal):
        return x
    return D(str(x))


@dataclass(frozen=True)
class Rates:
    """Per-TOKEN rates (not per million)."""

    usd_in: Decimal
    usd_out: Decimal
    usd_cache_read: Decimal | None = None
    usd_cache_write: Decimal | None = None
    usd_reasoning: Decimal | None = None  # None == reasoning billed as output

    def scaled(self, factor: Decimal) -> "Rates":
        def f(v: Decimal | None) -> Decimal | None:
            return None if v is None else v * factor

        return Rates(
            self.usd_in * factor,
            self.usd_out * factor,
            f(self.usd_cache_read),
            f(self.usd_cache_write),
            f(self.usd_reasoning),
        )


@dataclass(frozen=True)
class Price:
    """One live price row, straight out of `price`."""

    usd_in: Decimal
    usd_out: Decimal
    usd_cache_read: Decimal | None = None
    usd_cache_write: Decimal | None = None
    usd_reasoning: Decimal | None = None
    batch_discount: Decimal = D("0.5")
    overrides: Sequence[dict] = field(default_factory=tuple)
    # ~30% token inflation on Claude 4.7+ for the same text. Only used when the
    # caller has characters rather than a real token count.
    char_to_token: Decimal = D("0.25")

    @property
    def base(self) -> Rates:
        return Rates(
            self.usd_in,
            self.usd_out,
            self.usd_cache_read,
            self.usd_cache_write,
            self.usd_reasoning,
        )

    @classmethod
    def from_row(cls, row: dict) -> "Price":
        opt = lambda k: None if row.get(k) is None else _d(row[k])
        return cls(
            usd_in=_d(row["usd_in"]),
            usd_out=_d(row["usd_out"]),
            usd_cache_read=opt("usd_cache_read"),
            usd_cache_write=opt("usd_cache_write"),
            usd_reasoning=opt("usd_reasoning"),
            batch_discount=_d(row.get("batch_discount", "0.5")),
            overrides=tuple(row.get("overrides") or ()),
            char_to_token=_d(row.get("char_to_token", "0.25")),
        )


@dataclass(frozen=True)
class CostBreakdown:
    """Never just a total. The router logs which shapes fired, so a cost surprise
    is attributable rather than mysterious."""

    usd_total: Decimal
    usd_input: Decimal
    usd_output: Decimal
    usd_cache_read: Decimal
    usd_reasoning: Decimal
    rates: Rates
    applied: tuple[str, ...]  # e.g. ('time_of_day:0100-0400', 'band:>=200000', 'batch:x0.5')
    cliff_repriced_whole_request: bool

    def __float__(self) -> float:
        return float(self.usd_total)


# --- override selection ------------------------------------------------------


def _in_window(hhmm: int, start: int, end: int) -> bool:
    """HHMM window membership, half-open [start, end), wrap-around aware."""
    if start == end:
        return True  # degenerate: whole day
    if start < end:
        return start <= hhmm < end
    return hhmm >= start or hhmm < end  # wraps midnight


def _hhmm(at: datetime) -> int:
    # A naive datetime would be silently read as LOCAL time by astimezone(), which
    # on a UTC-6 host lands on the wrong side of DeepSeek's peak boundary for a
    # quarter of the day -- a 2x billing error that raises no exception anywhere.
    # Time-of-day pricing makes tz-awareness a correctness property, so refuse it.
    if at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("cost_fn requires a timezone-aware datetime (time-of-day pricing)")
    utc = at.astimezone(timezone.utc)
    return utc.hour * 100 + utc.minute


def _time_override(overrides: Iterable[dict], at: datetime) -> dict | None:
    now = _hhmm(at)
    for o in overrides:
        if "utc_start" in o and "utc_end" in o:
            if _in_window(now, int(o["utc_start"]), int(o["utc_end"])):
                return o
    return None


def _band_override(overrides: Iterable[dict], prompt_tokens: int) -> dict | None:
    """A CLIFF, not a marginal tier: the whole request reprices at the highest
    threshold the prompt REACHES. 201k tokens on xAI costs 2x on all 201k."""
    best, best_min = None, -1
    for o in overrides:
        if "min_prompt_tokens" in o:
            m = int(o["min_prompt_tokens"])
            if prompt_tokens >= m and m > best_min:
                best, best_min = o, m
    return best


def _rates_from(o: dict, fallback: Rates) -> Rates:
    def g(key: str, default: Decimal | None) -> Decimal | None:
        return _d(o[key]) if o.get(key) is not None else default

    return Rates(
        usd_in=g("prompt", fallback.usd_in),
        usd_out=g("completion", fallback.usd_out),
        usd_cache_read=g("input_cache_read", fallback.usd_cache_read),
        usd_cache_write=g("input_cache_write", fallback.usd_cache_write),
        usd_reasoning=g("internal_reasoning", fallback.usd_reasoning),
    )


def resolve_rates(
    price: Price, prompt_tokens: int, at: datetime
) -> tuple[Rates, tuple[str, ...], bool]:
    """Resolve the rates actually in force for this request.

    Order is deliberate. Time-of-day sets the day's rate; a length band then
    reprices the whole request RELATIVE to base. Applying the band's absolute
    numbers on top of a time override would silently discard the off-peak
    discount, so the band is applied as its ratio-to-base instead. No provider
    currently ships both shapes at once, but the composition has to be defined
    rather than discovered.
    """
    rates, applied, cliff = price.base, [], False

    t = _time_override(price.overrides, at)
    if t is not None:
        rates = _rates_from(t, rates)
        applied.append(f"time_of_day:{int(t['utc_start']):04d}-{int(t['utc_end']):04d}")

    b = _band_override(price.overrides, prompt_tokens)
    if b is not None:
        band = _rates_from(b, price.base)
        if t is None:
            rates = band
        else:
            ratio = band.usd_in / price.base.usd_in if price.base.usd_in else D(1)
            rates = rates.scaled(ratio)
        applied.append(f"band:>={int(b['min_prompt_tokens'])}")
        cliff = True

    return rates, tuple(applied), cliff


# --- the function ------------------------------------------------------------


def cost_fn(
    price: Price,
    *,
    prompt_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    reasoning_tokens: int = 0,
    at: datetime | None = None,
    batch: bool = False,
) -> CostBreakdown:
    """Cost of one call. `cost_fn(endpoint, prompt_tokens, expected_output, now)` --
    nothing simpler survives contact (section 5).

    `cached_input_tokens` is a SUBSET of prompt_tokens: cached tokens bill at the
    cache-read rate and the remainder at the input rate. Band thresholds are
    evaluated on the FULL prompt, because the provider bills on what it received,
    not on what it had to compute.

    `batch` applies the flat 50% (Anthropic/OpenAI/Gemini). It stacks
    MULTIPLICATIVELY with caching, which is why it is applied last, to every leg.
    """
    at = at or datetime.now(timezone.utc)
    if cached_input_tokens > prompt_tokens:
        raise ValueError("cached_input_tokens is a subset of prompt_tokens")
    for name, value in (
        ("prompt_tokens", prompt_tokens),
        ("output_tokens", output_tokens),
        ("cached_input_tokens", cached_input_tokens),
        ("reasoning_tokens", reasoning_tokens),
    ):
        if value < 0:
            raise ValueError(f"{name} must be >= 0")

    rates, applied, cliff = resolve_rates(price, prompt_tokens, at)

    fresh_in = prompt_tokens - cached_input_tokens
    # No cache-read rate published == cached tokens bill as ordinary input.
    cache_rate = rates.usd_cache_read if rates.usd_cache_read is not None else rates.usd_in
    # No separate reasoning rate == reasoning bills as output (the common case).
    reason_rate = rates.usd_reasoning if rates.usd_reasoning is not None else rates.usd_out

    usd_input = rates.usd_in * fresh_in
    usd_cache = cache_rate * cached_input_tokens
    usd_output = rates.usd_out * output_tokens
    usd_reason = reason_rate * reasoning_tokens

    if batch:
        f = price.batch_discount
        usd_input, usd_cache = usd_input * f, usd_cache * f
        usd_output, usd_reason = usd_output * f, usd_reason * f
        rates, applied = rates.scaled(f), applied + (f"batch:x{f}",)

    return CostBreakdown(
        usd_total=usd_input + usd_cache + usd_output + usd_reason,
        usd_input=usd_input,
        usd_output=usd_output,
        usd_cache_read=usd_cache,
        usd_reasoning=usd_reason,
        rates=rates,
        applied=applied,
        cliff_repriced_whole_request=cliff,
    )


def estimate_tokens_from_chars(price: Price, n_chars: int) -> int:
    """Only for pre-dispatch estimates when no tokenizer is available.

    Tokenizer skew is real and large: Claude 4.7+ emit ~30% more tokens for the
    same text, which partly erodes the headline per-token price advantage. The
    per-endpoint `char_to_token` is what keeps a cross-family cost comparison
    from being wrong by that margin.
    """
    return int((_d(n_chars) * price.char_to_token).to_integral_value())


def cheapest_first(priced: Iterable[tuple[Any, CostBreakdown]]) -> list[tuple[Any, CostBreakdown]]:
    return sorted(priced, key=lambda pc: pc[1].usd_total)
