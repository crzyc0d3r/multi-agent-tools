"""The harness entrypoint: plan -> pre-flight -> authorize -> dispatch -> write.

This is the container's CMD. It is deliberately structured so that everything
before `dispatch` runs without a single provider call, because the expensive
mistakes in this system all happen in the gap between deciding to run a sweep and
finding out what it cost.

`dispatch` is wired: seeded test_case rows, the eval virtual key, inspect_ai
(when installed) or a direct POST to TRANSPORT_BASE_URL, then write_samples().
It still refuses a catalog-sized run. First slice: `--kind smoke --limit 2 --k 3
--dispatch`. A live sweep that moves the index has not run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from decimal import Decimal

from switchboard import db
from switchboard.config import settings
from switchboard.harness.preflight import (
    BudgetExceeded,
    EndpointPlan,
    KillSwitchEngaged,
    authorize,
    batch_saving,
    estimate,
)
from switchboard.pricing import Price

log = logging.getLogger("switchboard.harness")

# Section 4's suite, with the per-task token shapes the plan's cost model uses.
# long_summarize is the outlier that dominates the input line on its own.
SUITE = {
    "code_gen": (200, 2_000, 800),
    "code_review": (150, 2_000, 800),
    "sql": (150, 2_000, 800),
    "structured_extract": (200, 2_000, 800),
    "long_summarize": (120, 40_000, 800),
    "tool_loop": (150, 2_000, 800),
    "classify_route": (200, 2_000, 800),
    "latency_chat": (120, 2_000, 800),
}

ENDPOINTS_SQL = """
SELECT e.id, m.slug, p.slug AS provider, m.open_weights,
       e.cap_reasoning_effort OR e.cap_reasoning_budget AS reasons,
       pr.usd_in, pr.usd_out, pr.usd_cache_read, pr.usd_cache_write,
       pr.usd_reasoning, pr.batch_discount, pr.overrides
FROM endpoint e
JOIN model m ON m.id = e.model_id
JOIN provider p ON p.id = e.provider_id
LEFT JOIN price pr ON pr.endpoint_id = e.id AND pr.effective_to IS NULL AND pr.confirmed
WHERE e.enabled AND e.circuit <> 'open'
ORDER BY e.id
"""


@dataclass
class SweepPlan:
    kind: str
    plans: list[EndpointPlan]
    k_samples: int

    @property
    def n_endpoints(self) -> int:
        return len({p.endpoint_id for p in self.plans})


def plan_sweep(kind: str = "full", *, k_samples: int = 3, limit: int | None = None,
               fraction: float = 1.0) -> SweepPlan:
    """Build the grid without calling anything.

    k is forced to 3+ because there is no deterministic eval available: temperature,
    top_p and top_k return a 400 on Claude 4.7+, and adaptive thinking on the
    current flagships is not budget-controllable. Every score therefore needs k
    samples with intervals, and harness cost is k x the naive N x M figure.
    """
    rows = db.fetchall(ENDPOINTS_SQL)
    if limit:
        rows = rows[:limit]

    plans: list[EndpointPlan] = []
    for r in rows:
        price = Price.from_row(r) if r["usd_in"] is not None else None
        for task, (n_items, prompt_tokens, output_tokens) in SUITE.items():
            n = max(1, int(n_items * fraction))
            plans.append(EndpointPlan(
                endpoint_id=r["id"],
                label=f'{r["provider"]}/{r["slug"]}:{task}',
                price=price,
                n_items=n,
                k_samples=k_samples,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                # Caching bites across the k repeats of a long prompt, which is
                # where it is worth having.
                cached_fraction=0.9 if prompt_tokens >= 10_000 else 0.0,
                # Unbounded output: roughly 3x visible output on reasoning models.
                reasoning_multiple=3.0 if r["reasons"] else 0.0,
                batch=settings.use_batch_api,
            ))
    return SweepPlan(kind, plans, k_samples)


def preflight_report(sweep: SweepPlan) -> dict:
    """Everything that must be known BEFORE a single call is dispatched."""
    est = estimate(sweep.plans)
    return {
        "kind": sweep.kind,
        "endpoints": sweep.n_endpoints,
        "k_samples": sweep.k_samples,
        "calls": est.calls,
        "usd_estimated": str(est.usd_total.quantize(Decimal("0.01"))),
        "usd_saved_by_batch_api": str(batch_saving(sweep.plans).quantize(Decimal("0.01"))),
        # Counted DISTINCT: `unpriced` has one entry per (endpoint, task) plan, so
        # len() reported 4,992 for 624 endpoints and read as a catalog failure.
        "endpoints_without_a_confirmed_price": len(
            {p.endpoint_id for p in sweep.plans if p.price is None}
        ),
        "cap_per_run": settings.usd_cap_per_run,
        "cap_per_endpoint": settings.usd_cap_per_endpoint,
    }


def dispatch(sweep: SweepPlan, run_id: str, *, allow_full: bool = False) -> dict:
    """Call the transport and write attempt rows. Refuses a catalog-sized run.

    Raising rather than silently no-oping is the point: a harness that appears
    to run and writes nothing is far worse than one that refuses.
    """
    from switchboard.harness.dispatch import DispatchRefused, dispatch as _dispatch
    from switchboard.keys import MissingKey

    try:
        return _dispatch(sweep, run_id, allow_full=allow_full)
    except (DispatchRefused, MissingKey) as exc:
        raise RuntimeError(str(exc)) from exc


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="switchboard.harness.run")
    ap.add_argument("--kind", default="smoke", choices=["smoke", "full", "deep"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="cap the endpoint count")
    ap.add_argument("--dispatch", action="store_true",
                    help="run the first slice (requires --limit unless --allow-full)")
    ap.add_argument("--allow-full", action="store_true",
                    help="permit a run larger than the first-slice cap; does not move a 60 percent index")
    args = ap.parse_args(argv)

    if args.dispatch and args.limit is None and not args.allow_full:
        log.error("refusing unbounded --dispatch. First slice: --kind smoke --limit 2 --k 3 --dispatch")
        return 2

    # Daily smoke is ~5% of the grid: it catches silent behaviour changes without
    # paying for a full sweep.
    fraction = 0.05 if args.kind == "smoke" else 1.0
    sweep = plan_sweep(args.kind, k_samples=args.k, limit=args.limit, fraction=fraction)
    report = preflight_report(sweep)
    print(json.dumps(report, indent=2))

    try:
        authorize(estimate(sweep.plans))
    except KillSwitchEngaged as exc:
        log.error("%s", exc)
        return 3
    except BudgetExceeded as exc:
        log.error("%s", exc)
        return 4

    if not args.dispatch:
        log.info("pre-flight only; pass --dispatch --limit 2 to run the first slice")
        return 0

    run_id = db.fetchone(
        "INSERT INTO run (kind, planned_attempts, usd_estimated, usd_cap) "
        "VALUES (%s,%s,%s,%s) RETURNING id::text AS id",
        (sweep.kind, report["calls"], report["usd_estimated"], settings.usd_cap_per_run),
    )["id"]
    try:
        result = dispatch(sweep, run_id, allow_full=args.allow_full)
    except RuntimeError as exc:
        log.error("%s", exc)
        db.execute("UPDATE run SET finished_at = now(), killed_reason = %s WHERE id = %s",
                   (str(exc)[:500], run_id))
        return 5
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
