"""The four routing stages, with no Docker, no keys, and no spend.

This is the same `route()` the data plane runs. The live samples later swap the
toy catalog for the real one and add LiteLLM on the far side of the decision.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.pricing import Price
from switchboard.router.classify import lexical_classifier
from switchboard.router.errors import NoFeasibleModel
from switchboard.router.policy import Policy
from switchboard.router.stages import hard_filter, route, score
from switchboard.router.types import Caps, Endpoint, RequestFeatures

NOW = datetime(2026, 8, 21, 15, 0, tzinfo=timezone.utc)
FULL = Caps(tools=True, json=True, strict_schema=True, vision=True, streaming=True)


def endpoint(
    id_: int,
    slug: str,
    *,
    tier: str,
    provider: str,
    usd_in: str,
    usd_out: str,
    lane: str = "normalized",
    zdr: bool = False,
    caps: Caps = FULL,
) -> Endpoint:
    return Endpoint(
        id=id_,
        model_slug=slug,
        family=slug.split("-")[0],
        tier=tier,
        provider=provider,
        provider_model_id=slug,
        api_path="/v1/messages" if lane == "passthrough" else "/v1/chat/completions",
        wire="anthropic_messages" if lane == "passthrough" else "openai_chat",
        lane=lane,
        ctx_in=200_000,
        max_out=8192,
        caps=caps,
        zdr=zdr,
        price=Price.from_row({"usd_in": usd_in, "usd_out": usd_out}),
    )


# A tiny catalog that still has the tensions the real one has: a cheap ZDR
# model, a mid generalist, a frontier passthrough-only Claude, and a vision
# model that is not ZDR.
CATALOG = [
    endpoint(1, "flash-lite", tier="cheap", provider="google",
             usd_in="0.0000001", usd_out="0.0000004", zdr=True),
    endpoint(2, "sonnet", tier="high", provider="anthropic",
             usd_in="0.000003", usd_out="0.000015"),
    endpoint(3, "opus-native", tier="frontier", provider="anthropic",
             usd_in="0.000015", usd_out="0.000075", lane="passthrough"),
    endpoint(4, "vision-mid", tier="mid", provider="openai",
             usd_in="0.000002", usd_out="0.000008",
             caps=Caps(tools=True, json=True, vision=True, streaming=True)),
]


def features(text: str, **kw) -> RequestFeatures:
    base = dict(
        session_id="offline",
        model="auto",
        prompt_tokens=max(1, len(text) // 3),
        max_tokens=500,
        text=text,
        accepts_anthropic=False,
    )
    base.update(kw)
    return RequestFeatures(**base)


def show(title: str, req: RequestFeatures) -> None:
    print(f"\n== {title} ==")
    task, conf, difficulty = lexical_classifier(req)
    print(f"  classify     {task}  conf={conf:.2f}  difficulty={difficulty}")
    print(f"  caller       model={req.model}  anthropic={req.accepts_anthropic}  "
          f"zdr={req.zdr}  max_usd={req.max_usd}")

    kept, killed = hard_filter(req, CATALOG)
    print(f"  hard filter  {len(kept)} feasible, {len(killed)} eliminated")
    for ep, why in killed:
        print(f"               - {ep.model_slug:16} {why}")

    try:
        decision = route(
            req, CATALOG, Policy(), lambda *_: None, lexical_classifier, now=NOW,
        )
    except NoFeasibleModel as exc:
        print(f"  decision     no_feasible_model: {exc}")
        return

    print(f"  chosen       {decision.endpoint.provider}/{decision.endpoint.model_slug}  "
          f"reason={decision.reason}  propensity={decision.propensity}")
    if decision.tie_broken_on:
        print(f"  tie          broken on {decision.tie_broken_on}")
    scored = score(kept, req, Policy(), lambda *_: None, task, difficulty, NOW)
    print("  utilities")
    for row in scored:
        priced = "priced" if row.priced else "unpriced"
        print(f"               {row.endpoint.model_slug:16}  "
              f"u={row.utility:+.3f}  ${row.usd}  {row.source}/{priced}")


def main() -> None:
    sql = "SELECT name, email FROM users JOIN orders ON orders.user_id = users.id"
    extract = "Extract the fields from this invoice and return only JSON."
    code = "Write a Python function that merges two sorted lists."
    chat = "hello, how are you?"

    show("auto / sql", features(sql))
    show("auto:cheap / sql", features(sql, model="auto:cheap"))
    show("auto:quality / sql", features(sql, model="auto:quality"))
    show("auto:fast / chat", features(chat, model="auto:fast"))
    print("  note         cold catalog: p95 is unknown, so latency is a wash and")
    print("               quality/cost still decide. a live fit is what makes auto:fast fast.")

    # Lane B is infeasible on the OpenAI wire. Same catalog, Anthropic caller
    # can reach opus-native; an OpenAI caller never can.
    show("openai caller cannot be handed Lane B", features(code, model="auto:quality"))
    show(
        "anthropic caller can reach passthrough",
        features(code, model="auto:quality", accepts_anthropic=True),
    )

    show("ZDR request drops non-ZDR endpoints", features(extract, zdr=True))
    show("explicit override skips every stage", features(chat, model="sonnet"))
    show(
        "unknown explicit id is a 400, not a silent substitution",
        features(chat, model="definitely-not-a-model"),
    )
    show(
        "max_usd is a ceiling -- unsatisfied means no_feasible_model",
        features(code, model="auto:quality", max_usd=Decimal("0.0000001")),
    )


if __name__ == "__main__":
    main()
