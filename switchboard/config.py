"""Configuration. Everything the plan calls a point-in-time snapshot is DATA,
not a constant: model ids, prices and framework versions are re-resolved from the
live endpoints at build time and stored in the database, never compiled in here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _b(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    dsn: str = field(default_factory=lambda: os.environ.get(
        "SWITCHBOARD_DSN", "postgresql://switchboard:switchboard@localhost:5433/switchboard"))
    transport_base_url: str = field(default_factory=lambda: os.environ.get(
        "TRANSPORT_BASE_URL", "http://localhost:4001"))
    transport_api_key: str = field(default_factory=lambda: os.environ.get("TRANSPORT_API_KEY", ""))

    # Door 6. Default off: on, this is a full prompt/response lake in Postgres,
    # immediately in scope for retention policy, encryption, DSARs and breach
    # exposure. The middle path (hash always, text only on harvest) is unconditional.
    store_prompts: bool = field(default_factory=lambda: _b("STORE_PROMPTS_IN_SPEND_LOGS"))
    harvest_sample_rate: float = field(default_factory=lambda: _f("HARVEST_SAMPLE_RATE", 0.02))

    # Door 5, decided per tier.
    cot_retention_raw: str = field(default_factory=lambda: os.environ.get("COT_RETENTION_RAW", "raw"))
    cot_retention_summary: str = field(default_factory=lambda: os.environ.get("COT_RETENTION_SUMMARY", "none"))

    # Cost control (section 4). A global kill switch that a human can flip without
    # a deploy is the difference between a bad night and a bad invoice.
    usd_cap_per_run: float = field(default_factory=lambda: _f("HARNESS_USD_CAP_PER_RUN", 250.0))
    usd_cap_per_endpoint: float = field(default_factory=lambda: _f("HARNESS_USD_CAP_PER_ENDPOINT", 25.0))
    kill_switch: bool = field(default_factory=lambda: _b("HARNESS_KILL_SWITCH"))
    use_batch_api: bool = field(default_factory=lambda: _b("HARNESS_USE_BATCH_API", True))

    # The decision-latency budget the design is accountable to. Measured on every
    # request into route_decision.decide_ms rather than asserted in a README.
    decide_budget_ms: float = field(default_factory=lambda: _f("ROUTER_DECIDE_BUDGET_MS", 25.0))

    # Vendored registry (Decision #4), pinned by commit SHA. MIT, standalone,
    # 3,111 entries -- the asset that costs a year to rebuild. Consumed without
    # adopting the dependency.
    registry_sha: str = "4307b34aca8b2fab302ab84f910583c834879699"
    registry_path: str = field(default_factory=lambda: os.environ.get(
        "REGISTRY_PATH", "vendor/model_prices_and_context_window.json"))


AUTO_MODES = ("auto", "auto:cheap", "auto:quality", "auto:fast")

# Catalog endpoints. The first two need NO credentials, which is why P0 produces
# a useful artifact with zero key management.
CATALOG_ENDPOINTS = {
    "openrouter": "https://openrouter.ai/api/v1/models",
    "openrouter_zdr": "https://openrouter.ai/api/v1/endpoints/zdr",
    "vercel": "https://ai-gateway.vercel.sh/v1/models",
    "anthropic": "https://api.anthropic.com/v1/models",
    "openai": "https://api.openai.com/v1/models",
}

REGISTRY_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/"
    "{sha}/model_prices_and_context_window.json"
)

settings = Settings()
