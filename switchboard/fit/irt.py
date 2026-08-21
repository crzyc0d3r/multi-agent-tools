"""The index fit: IRT sigmoid, bootstrap CIs, hierarchical shrinkage.

Don't invent this. Epoch AI's Capabilities Index publishes the exact method:

    performance = sigmoid(discrimination * (capability - difficulty))

with uncertainty from bootstrap resampling. The property that makes it worth the
trouble over a plain mean is that it lets you compare models that were never
evaluated on the same benchmark.

Three statistical properties here are REQUIRED, not refinements:

  * bootstrap resamples ITEMS, not attempts -- items are the unit of independent
    variation, and resampling attempts treats k samples of one question as k
    independent questions, understating the interval by roughly sqrt(k);
  * shrinkage toward a family/tier prior, because an argmax over hundreds of
    under-sampled cells systematically selects whichever model got lucky;
  * below ~200 items the CLT breaks down, so Wilson intervals rather than normal
    approximations for a single pass rate.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

# --- intervals ---------------------------------------------------------------


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval.

    Below ~200 items the normal approximation is not merely imprecise, it is
    wrong in a specific direction: it produces intervals that cross 0 and 1 and
    that are far too narrow near the boundaries -- exactly where a good model's
    pass rate sits.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (max(0.0, (centre - spread) / d), min(1.0, (centre + spread) / d))


@dataclass(frozen=True)
class CellFit:
    quality_raw: float
    quality: float          # shrunk
    quality_lo: float
    quality_hi: float
    n_scored: int
    n_items: int
    capability: float | None = None
    discrimination: float | None = None


def bootstrap_ci(
    by_item: dict[int, Sequence[float]],
    rounds: int = 1_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap CI resampling ITEMS.

    `by_item` maps test_case_id -> that item's scores across k samples. Each
    bootstrap round resamples the ITEM KEYS with replacement and averages within
    the drawn items, which is what preserves the within-item correlation between
    repeated samples. Resampling the flat list of attempts instead would treat k
    samples of one question as k independent questions and report an interval
    roughly sqrt(k) too narrow.

    `seed` is fixed so a fit is reproducible: an interval that moves when you
    recompute it is not evidence about the model.
    """
    items = list(by_item)
    if len(items) < 2:
        return (0.0, 1.0)

    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        drawn = [by_item[items[rng.randrange(len(items))]] for _ in range(len(items))]
        flat = [s for scores in drawn for s in scores]
        if flat:
            means.append(sum(flat) / len(flat))

    if not means:
        return (0.0, 1.0)
    means.sort()
    lo = means[max(0, int((alpha / 2) * len(means)) - 1)]
    hi = means[min(len(means) - 1, int((1 - alpha / 2) * len(means)))]
    return (lo, hi)


# --- shrinkage ---------------------------------------------------------------


def shrink(observed: float, n: int, prior_mean: float, prior_n: float) -> float:
    """Hierarchical shrinkage toward the family/tier prior.

    A simple Beta-Binomial posterior mean: the prior carries `prior_n`
    pseudo-observations, so a cell with n=5 is dominated by its family prior and
    a cell with n=500 is barely moved. This is the mechanism that stops a lucky
    5-item 0.99 from ever being taken at face value.
    """
    if n <= 0:
        return prior_mean
    return (observed * n + prior_mean * prior_n) / (n + prior_n)


def family_prior(cells: Sequence[tuple[float, int]]) -> tuple[float, float]:
    """Pool a family's cells into (prior_mean, prior_n).

    prior_n is a pseudo-count, deliberately modest: a prior strong enough to
    overwhelm real evidence would simply replace the winner's curse with a
    different bias, one that always says every model is average.
    """
    total_n = sum(n for _, n in cells)
    if total_n == 0:
        return (0.5, 5.0)
    mean = sum(q * n for q, n in cells) / total_n
    return (mean, min(25.0, max(5.0, total_n / max(len(cells), 1) * 0.15)))


def leave_one_out_prior(
    cells: Sequence[tuple[float, int]],
    index: int,
    backstop_mean: float,
    backstop_n: float = 8.0,
) -> tuple[float, float]:
    """The prior for ONE cell, computed from its family EXCLUDING that cell.

    Without the exclusion a single-member family shrinks toward its own observed
    mean, which is a no-op -- and a brand-new model alone in its family is
    precisely the case where the winner's curse is worst and shrinkage matters
    most. Observed directly: a 10-sample cell scoring a perfect 1.0 came through
    the fit as a shrunk 1.0.

    `backstop_mean` is the wider pool (tier, then global). When the family has no
    other members there is genuinely nothing family-specific to say, so the cell
    falls back to what the rest of the fleet does on this task -- which is the
    tier prior the plan names alongside the family one.
    """
    others = [c for i, c in enumerate(cells) if i != index]
    total_n = sum(n for _, n in others)
    if total_n == 0:
        return (backstop_mean, backstop_n)

    family_mean = sum(q * n for q, n in others) / total_n
    family_n = min(25.0, max(5.0, total_n / max(len(others), 1) * 0.15))

    # A one-sibling family is weak evidence about a family. Blend it toward the
    # wider pool rather than trusting it outright.
    if len(others) < 3:
        weight = len(others) / 3.0
        blended = family_mean * weight + backstop_mean * (1 - weight)
        return (blended, max(backstop_n, family_n))
    return (family_mean, family_n)


# --- IRT ---------------------------------------------------------------------


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)  # avoids overflow on large negative x
    return e / (1.0 + e)


def irt_predict(capability: float, difficulty: float, discrimination: float) -> float:
    return sigmoid(discrimination * (capability - difficulty))


def fit_capability(
    observations: Sequence[tuple[float, float, float]],
    discrimination: float = 1.0,
    iterations: int = 200,
    lr: float = 0.35,
) -> float:
    """Fit one endpoint's latent capability by gradient ascent on the Bernoulli
    log-likelihood, with item difficulties held fixed.

    Difficulties are fixed on purpose: jointly fitting both from our own sparse
    grid is unidentifiable without an anchor set, and the failure mode is silent
    -- capability and difficulty trade off against each other and the numbers
    drift while the fit looks fine.

    `observations` is [(score, difficulty, weight)].
    """
    if not observations:
        return 0.0
    theta = 0.0
    for _ in range(iterations):
        grad = 0.0
        for score, difficulty, weight in observations:
            p = irt_predict(theta, difficulty, discrimination)
            grad += weight * discrimination * (score - p)
        total_w = sum(w for _, _, w in observations) or 1.0
        theta += lr * grad / total_w
        if abs(grad / total_w) < 1e-7:
            break
    return theta


def fit_cell(
    by_item: dict[int, Sequence[float]],
    prior_mean: float,
    prior_n: float,
    *,
    bootstrap_rounds: int = 1_000,
    seed: int = 0,
) -> CellFit:
    """Fit one (endpoint x task x difficulty) cell from raw per-item scores."""
    flat = [s for scores in by_item.values() for s in scores]
    n_scored, n_items = len(flat), len(by_item)
    if n_scored == 0:
        return CellFit(0.0, prior_mean, 0.0, 1.0, 0, 0)

    raw = sum(flat) / n_scored
    lo, hi = bootstrap_ci(by_item, rounds=bootstrap_rounds, seed=seed)

    # Under ~200 items the bootstrap on few distinct items is itself unreliable,
    # so the Wilson interval on the item count is used as a floor on the width.
    # An interval that is too NARROW is the dangerous direction: it turns noise
    # into a decision the tie rule would otherwise have caught.
    if n_items < 200:
        w_lo, w_hi = wilson(raw * n_items, n_items)
        lo, hi = min(lo, w_lo), max(hi, w_hi)

    return CellFit(
        quality_raw=raw,
        quality=shrink(raw, n_items, prior_mean, prior_n),
        quality_lo=lo,
        quality_hi=hi,
        n_scored=n_scored,
        n_items=n_items,
    )


# --- paired comparison -------------------------------------------------------


def paired_delta(
    a_by_item: dict[int, Sequence[float]],
    b_by_item: dict[int, Sequence[float]],
    rounds: int = 1_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float, int]:
    """Paired difference on IDENTICAL items, with its own interval.

    "Never overlap two independently-computed marginal CIs -- that's the single
    largest free variance reduction available, and it's always available to a
    router." Two marginal intervals can overlap while the paired difference is
    unambiguous, because pairing removes the item-difficulty variance that
    dominates both marginals.

    Returns (delta, lo, hi, n_common).
    """
    common = sorted(set(a_by_item) & set(b_by_item))
    if len(common) < 2:
        return (0.0, -1.0, 1.0, len(common))

    per_item = {
        i: [sum(a_by_item[i]) / len(a_by_item[i]) - sum(b_by_item[i]) / len(b_by_item[i])]
        for i in common
    }
    delta = sum(v[0] for v in per_item.values()) / len(per_item)
    lo, hi = bootstrap_ci(per_item, rounds=rounds, alpha=alpha, seed=seed)
    return (delta, lo, hi, len(common))


def is_tie(lo: float, hi: float) -> bool:
    """A paired interval containing zero is a TIE, and the decision falls through
    to cost and then latency. This is what stops the router thrashing on noise
    and turns a statistical limitation into the cost-saving feature."""
    return lo <= 0.0 <= hi


# --- what n buys you ---------------------------------------------------------


def detectable_gap(n_items: int, base_rate: float = 0.70, rho: float = 0.5) -> float:
    """Roughly the smallest true difference detectable at this item count.

    Calibrated against the plan's figures at base rate 0.70 and item-level
    correlation rho=0.5: ~180 items for 10pp, ~690 for 5pp, ~1,880 for 3pp.
    Inverted, 50 items resolves nothing finer than ~18pp and 200 items ~9pp.

    Exposed so the scheduler can refuse to publish a comparison the sample size
    cannot support, rather than reporting a 55:45 on 100 contested items as a
    result.
    """
    if n_items <= 1:
        return 1.0
    var = 2 * base_rate * (1 - base_rate) * (1 - rho)
    return 2.8 * math.sqrt(var / n_items)


def n_for_gap(gap: float, base_rate: float = 0.70, rho: float = 0.5) -> int:
    if gap <= 0:
        return 10 ** 9
    var = 2 * base_rate * (1 - base_rate) * (1 - rho)
    return max(2, math.ceil(var * (2.8 / gap) ** 2))
