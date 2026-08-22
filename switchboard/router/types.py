"""Value types shared by the routing stages.

Deliberately plain and DB-free: every stage in `stages.py` is a pure function over
these, so the four-stage decision is unit-testable without Postgres, without a
provider key, and without spending anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from switchboard.pricing import Price

Lane = Literal["normalized", "passthrough"]
Wire = Literal["openai_chat", "anthropic_messages"]


@dataclass(frozen=True)
class Caps:
    tools: bool = False
    parallel_tools: bool = False
    json: bool = False
    strict_schema: bool = False
    vision: bool = False
    audio: bool = False
    pdf: bool = False
    streaming: bool = True
    batch: bool = False
    cache: bool = False
    # Section 4: temperature/top_p/top_k now 400 on Claude 4.7+. A router
    # normalizing an OpenAI request (which routinely carries temperature) into an
    # Anthropic one MUST strip these or every call to a current Claude model fails.
    temperature: bool = True
    top_p: bool = True
    reasoning_effort: bool = False
    reasoning_budget: bool = False


@dataclass(frozen=True)
class Endpoint:
    """The routing unit: (model, provider, endpoint, quantization).

    NOT a model id. The same open-weight model served at different quantization
    levels by different hosts is empirically a different model, and collapsing
    them quietly averages away the thing being measured.
    """

    id: int
    model_slug: str
    family: str
    tier: str  # frontier | high | mid | cheap | fast
    provider: str
    provider_model_id: str
    api_path: str
    wire: Wire
    lane: Lane
    quantization: str = "unknown"

    ctx_in: int = 8192
    max_out: int | None = None
    caps: Caps = field(default_factory=Caps)
    zdr: bool = False
    no_training: bool = False
    circuit: str = "closed"  # closed | half_open | open
    state: str = "stable"
    ratelimit_bucket: str | None = None
    price: Price | None = None
    covered_model: bool = False

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.provider_model_id}@{self.quantization}:{self.api_path}"


@dataclass(frozen=True)
class Cell:
    """One index cell: (endpoint x task x difficulty). Never a scalar per model.

    The entire value of routing comes from the fact that a cheap model handles an
    easy extraction perfectly well while a hard one needs a frontier model, so a
    single "Model X is 87" number is useless here.
    """

    endpoint_id: int
    task_type_id: str
    difficulty: int
    n_scored: int
    n_infra_fail: int = 0
    quality: float = 0.0  # SHRUNK toward the family/tier prior, never raw
    quality_raw: float = 0.0
    quality_lo: float = 0.0
    quality_hi: float = 1.0
    p50_latency_ms: int | None = None
    p95_latency_ms: int | None = None
    usd_per_case: Decimal | None = None
    refusal_rate: float = 0.0
    schema_ok_rate: float = 1.0
    tool_ok_rate: float = 1.0
    norm_loss: bool | None = None


@dataclass(frozen=True)
class RequestFeatures:
    """What stage 2 is actually allowed to reason about.

    `accepts_anthropic` is the lane contract from section 2 made explicit: it is a
    property of the CALLER's wire format, not a preference. If the caller speaks
    OpenAI shape, a passthrough-only endpoint is INFEASIBLE, not merely worse.
    """

    session_id: str
    model: str  # 'auto' | 'auto:cheap' | ... | an explicit endpoint/model id
    prompt_tokens: int
    max_tokens: int = 1024
    tools: bool = False
    parallel_tools: bool = False
    schema: bool = False
    strict_schema: bool = False
    images: bool = False
    audio: bool = False
    pdf: bool = False
    streaming: bool = False
    zdr: bool = False
    accepts_anthropic: bool = False
    allowed_providers: tuple[str, ...] | None = None
    max_usd: Decimal | None = None
    quality_floor: float | None = None
    latency_budget_ms: int | None = None
    text: str = ""

    @property
    def context_needed(self) -> int:
        return self.prompt_tokens + self.max_tokens


@dataclass(frozen=True)
class Scored:
    endpoint: Endpoint
    utility: float
    cell: Cell | None  # None == cold start, scored off the static tier table
    usd: Decimal
    # False == no CONFIRMED price, so `usd` is a conservative worst-case stand-in
    # rather than a measurement. Logged, so a decision can be read back honestly.
    priced: bool
    p95_latency_ms: int | None
    source: str  # 'index' | 'static_tier'


@dataclass(frozen=True)
class Decision:
    """Everything route_decision needs, assembled at decision time.

    Door 1: `candidates`, `eliminated`, `fit_id` and `propensity` cannot be
    backfilled onto historical rows. Without them every future policy change needs
    a fresh live A/B costing real money and weeks of traffic.
    """

    endpoint: Endpoint
    reason: str  # explicit | sticky | index | static_tier | cascade
    propensity: float
    candidates: tuple[Scored, ...] = ()
    eliminated: tuple[tuple[Endpoint, str], ...] = ()
    task_type_id: str | None = None
    difficulty: int | None = None
    classifier_conf: float | None = None
    fit_id: str | None = None
    policy_version: str | None = None
    auto_mode: str = "auto"
    tie_broken_on: str | None = None
    escalate_to: Endpoint | None = None
    verify: str | None = None
    decide_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
