"""Cost pre-flight, caps, and the kill switch.

Cross a few hundred endpoints against a few hundred items against k repeats on a
daily cadence and you are at six-figure call counts per day before anyone
notices. So: estimate spend BEFORE dispatch, hard per-run and per-endpoint caps,
and a global kill switch a human can flip without a deploy.

The estimate uses the same `cost_fn` the router uses, which is the point -- a
pre-flight computed by a second, simpler cost model would disagree with the
invoice in exactly the cases that matter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Sequence

from switchboard.config import settings
from switchboard.pricing import Price, cost_fn


def kill_switch_engaged() -> bool:
    """Read at CALL time, never at import.

    Settings is a frozen dataclass built once at import, so a kill switch read
    from it can only be changed by restarting the process -- which makes it a
    deploy, not a kill switch. The whole value of this control is that a human
    can stop a running 3am sweep in the next few seconds.
    """
    import os

    return os.environ.get("HARNESS_KILL_SWITCH", "").strip().lower() in {"1", "true", "yes", "on"}


class KillSwitchEngaged(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class EndpointPlan:
    endpoint_id: int
    label: str
    price: Price | None
    n_items: int
    k_samples: int
    prompt_tokens: int
    output_tokens: int
    cached_fraction: float = 0.0
    # Unbounded output is the line that blows up an estimate. Reasoning models
    # make output cost unbounded because thinking length is not controllable, and
    # it runs roughly 3x visible output on half the fleet.
    reasoning_multiple: float = 0.0
    batch: bool = True


@dataclass(frozen=True)
class Estimate:
    usd_total: Decimal
    calls: int
    per_endpoint: dict[int, Decimal] = field(default_factory=dict)
    unpriced: tuple[str, ...] = ()

    def __float__(self) -> float:
        return float(self.usd_total)


def estimate(plans: Sequence[EndpointPlan], at: datetime | None = None) -> Estimate:
    """Estimate a sweep before spending a cent of it.

    Prompt caching is applied across the k repeats of a long prompt, which is
    where it actually bites: the first sample pays full input, the rest read from
    cache. Modelling caching as a flat discount on the whole run overstates the
    saving on short prompts and understates it on long ones.
    """
    at = at or datetime.now(timezone.utc)
    total = Decimal(0)
    per_endpoint: dict[int, Decimal] = {}
    unpriced: list[str] = []
    calls = 0

    for p in plans:
        calls += p.n_items * p.k_samples
        if p.price is None:
            # An unpriced endpoint is NOT free. Reporting it separately keeps a
            # missing price from silently flattering the estimate.
            unpriced.append(p.label)
            continue

        sub = Decimal(0)
        for sample in range(p.k_samples):
            cached = 0 if sample == 0 else int(p.prompt_tokens * p.cached_fraction)
            c = cost_fn(
                p.price,
                prompt_tokens=p.prompt_tokens,
                output_tokens=p.output_tokens,
                cached_input_tokens=cached,
                reasoning_tokens=int(p.output_tokens * p.reasoning_multiple),
                at=at,
                batch=p.batch,
            )
            sub += c.usd_total * p.n_items

        per_endpoint[p.endpoint_id] = sub
        total += sub

    return Estimate(total, calls, per_endpoint, tuple(unpriced))


def authorize(est: Estimate, *, usd_cap_per_run: float | None = None,
              usd_cap_per_endpoint: float | None = None) -> Estimate:
    """Gate a run. Raises rather than warning: a warning in an unattended 3am job
    is the same as no check at all."""
    if kill_switch_engaged():
        raise KillSwitchEngaged(
            "HARNESS_KILL_SWITCH is set; no dispatch. Unset it to resume."
        )

    run_cap = Decimal(str(usd_cap_per_run if usd_cap_per_run is not None else settings.usd_cap_per_run))
    ep_cap = Decimal(str(usd_cap_per_endpoint if usd_cap_per_endpoint is not None
                         else settings.usd_cap_per_endpoint))

    if est.usd_total > run_cap:
        raise BudgetExceeded(
            f"estimated ${est.usd_total:.2f} exceeds the per-run cap of ${run_cap:.2f} "
            f"({est.calls} calls). Raise HARNESS_USD_CAP_PER_RUN deliberately or cut the grid."
        )
    for endpoint_id, usd in est.per_endpoint.items():
        if usd > ep_cap:
            raise BudgetExceeded(
                f"endpoint {endpoint_id} estimated ${usd:.2f} exceeds the per-endpoint "
                f"cap of ${ep_cap:.2f}. One runaway endpoint must not consume a whole run."
            )
    return est


def batch_saving(plans: Sequence[EndpointPlan], at: datetime | None = None) -> Decimal:
    """What skipping the Batch API would cost.

    "Skipping the Batch API doubles everything -- it is the single cheapest
    decision in this plan." Quantified per run rather than asserted, so the
    number appears in the run record and nobody has to take it on faith.
    """
    with_batch = estimate([EndpointPlan(**{**p.__dict__, "batch": True}) for p in plans], at)
    without = estimate([EndpointPlan(**{**p.__dict__, "batch": False}) for p in plans], at)
    return without.usd_total - with_batch.usd_total


def guardrails_for_agentic(max_turns: int = 20, max_tool_calls: int = 60,
                           wall_clock_s: int = 900) -> dict:
    """Agentic evals need ceilings or one loop burns thousands.

    Returned as plain config so the harness applies identical ceilings to every
    agentic task rather than each task inventing its own.
    """
    return {"max_turns": max_turns, "max_tool_calls": max_tool_calls,
            "wall_clock_s": wall_clock_s}


def quorum_met(completed: int, planned: int, threshold: float = 0.95) -> bool:
    """Completeness quorum: if a run dies at 60%, the index does NOT move.

    Publishing a fit from a partial sweep produces an index reflecting whichever
    providers happened to be up -- a systematic bias that looks exactly like a
    quality finding.
    """
    return planned > 0 and (completed / planned) >= threshold
