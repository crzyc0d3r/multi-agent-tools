"""Hard-filter knobs that actually change feasibility.

`switchboard.max_usd`, `switchboard.zdr`, and `switchboard.allowed_providers`
are constraints, not preferences. A request no endpoint can satisfy is a 400
`no_feasible_model` with a count of which filter killed how many candidates --
not a 503.

`quality_floor` and `latency_budget_ms` are accepted on the wire today but are
not applied in `stages.py`. They are omitted here on purpose.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import print_call, post_json, require_catalog

PROMPT = "Classify this ticket as billing, outage, or how-to. Reply with one label."


def send(title: str, switchboard: dict, model: str = "auto") -> None:
    call = post_json(
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 64,
            "switchboard": switchboard,
        },
    )
    print_call(title, call)


def main() -> None:
    require_catalog()
    send("no extra constraints", {})
    send("ZDR only -- Covered Models are eliminated here, not at dispatch", {"zdr": True})
    send(
        "one provider -- everyone else dies with provider_not_allowed",
        {"allowed_providers": ["openrouter"]},
    )
    send(
        "impossible provider list -- expect no_feasible_model",
        {"allowed_providers": ["definitely-not-a-provider"]},
    )
    # 624 of 658 catalog endpoints had no confirmed price on 2026-08-21.
    # An unpriced endpoint can never satisfy max_usd, whatever the ceiling.
    send(
        "tiny max_usd -- ceiling, not a preference; unpriced endpoints cannot qualify",
        {"max_usd": 0.0000001},
        model="auto:cheap",
    )


if __name__ == "__main__":
    main()
