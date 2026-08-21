"""Policy: weights, the static tier table, and propensity.

The static tier table is the PRIMARY path, not a fallback. The index only ever
overrides it where a cell's n clears the min-n gate -- which is what lets the
router ship before any sweep has finished, and what stops an under-sampled cell
from winning on luck.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from switchboard.config import AUTO_MODES
from switchboard.router.types import Scored


@dataclass(frozen=True)
class Weights:
    quality: float
    cost: float
    latency: float
    risk: float


# Sane defaults matching db/migrations/009_seed.sql. The database is authoritative;
# these exist so the module is importable and testable without one.
DEFAULT_WEIGHTS = {
    "auto": Weights(1.00, 0.55, 0.20, 0.60),
    "auto:cheap": Weights(0.60, 1.30, 0.20, 0.60),
    "auto:quality": Weights(1.60, 0.15, 0.10, 0.80),
    "auto:fast": Weights(0.80, 0.30, 1.40, 0.60),
}

DEFAULT_STATIC_TIER = {
    "frontier": 0.90, "high": 0.86, "mid": 0.78, "cheap": 0.66, "fast": 0.63,
}

VERIFIERS = {
    "code_gen": "run_unit_tests",
    "sql": "execute_against_golden",
    "structured_extract": "jsonschema_validate",
    "tool_loop": "goal_state_reached",
    "classify_route": "exact_label_match",
}


@dataclass(frozen=True)
class Policy:
    version: str = "v1"
    weights: dict[str, Weights] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    # Section 3: a hard minimum-n gate before a cell is eligible to WIN. Taking an
    # argmax over hundreds of under-sampled cells systematically selects whichever
    # model got lucky -- the winner's curse -- and makes the router worse than
    # random on the tail. A required property, not a v2 refinement.
    min_n: int = 30
    min_conf: float = 0.55
    explore_bonus: float = 0.05
    # An unmeasured cell is not a flawless one. Cold candidates carry a small
    # risk prior so "no evidence of refusals" does not score as "no refusals".
    cold_risk_prior: float = 0.05
    explore_budget_frac: float = 0.02
    session_ttl_s: int = 1800
    cascade: bool = False
    floors: dict[str, float] = field(default_factory=dict)
    static_tier: dict[str, dict[str, float]] = field(default_factory=dict)
    auto_modes: tuple[str, ...] = AUTO_MODES
    # Softmax temperature for propensity. Not used to CHOOSE -- selection stays
    # deterministic -- only to attach a defensible P(action | policy) to the log.
    propensity_temp: float = 0.25

    @property
    def verifiable(self) -> frozenset[str]:
        return frozenset(VERIFIERS)

    def weights_for(self, auto_mode: str) -> Weights:
        return self.weights.get(auto_mode, self.weights["auto"])

    def static_tier_utility(self, tier: str, task: str) -> float:
        per_task = self.static_tier.get(task)
        if per_task and tier in per_task:
            return per_task[tier]
        return DEFAULT_STATIC_TIER.get(tier, 0.5)

    def floor_for(self, task: str) -> float:
        return self.floors.get(task, 0.75)

    def verifier_for(self, task: str) -> str | None:
        return VERIFIERS.get(task)

    def propensity_of(self, chosen: Scored, scored: Sequence[Scored]) -> float:
        """P(choosing this | policy). Door 1 -- CANNOT be backfilled.

        Selection is argmax, so the honest propensity for a deterministic policy is
        1.0. Recording that instead of a fabricated distribution matters: an
        off-policy estimator fed invented propensities returns a confident wrong
        answer rather than a wide one. A softmax value is only recorded when the
        policy is actually sampling (explore bonus in play).
        """
        if not scored:
            return 1.0
        import math

        utilities = [s.utility for s in scored]
        top = max(utilities)
        # Deterministic argmax with a unique winner: propensity is exactly 1.
        if sum(1 for u in utilities if u >= top - 1e-12) == 1 and chosen.utility >= top - 1e-12:
            return 1.0
        exps = [math.exp((u - top) / max(self.propensity_temp, 1e-6)) for u in utilities]
        total = sum(exps)
        idx = next((i for i, s in enumerate(scored) if s is chosen), None)
        if idx is None or total <= 0:
            return 1.0 / len(scored)
        # Clamped away from zero: a zero propensity makes an IPS estimator divide
        # by zero, which is how off-policy evaluation silently produces infinities.
        return max(exps[idx] / total, 1e-6)


def policy_from_row(row: dict, static_tier: dict[str, dict[str, float]] | None = None) -> Policy:
    w = {k: Weights(**v) for k, v in (row.get("weights") or {}).items()}
    return Policy(
        version=row["version"],
        weights=w or dict(DEFAULT_WEIGHTS),
        min_n=int(row.get("min_n", 30)),
        min_conf=float(row.get("min_conf", 0.55)),
        explore_bonus=float(row.get("explore_bonus", 0.05)),
        explore_budget_frac=float(row.get("explore_budget_frac", 0.02)),
        session_ttl_s=int(row.get("session_ttl_s", 1800)),
        cascade=bool(row.get("cascade", False)),
        floors=dict(row.get("floors") or {}),
        static_tier=static_tier or {},
    )
