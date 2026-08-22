"""Two endpoints, one per wire format -- Option A.

/v1/chat/completions is Lane A only. A caller there can never be handed
passthrough (Lane B) bytes: named SSE events, split usage, pause_turn.
/v1/messages can reach both. /v1/models.switchboard.reachable_on says so
up front so a client does not have to discover it by failing.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import get_json, print_call, post_json, require_catalog

PROMPT = "Write a Python function that reverses a string."


def main() -> None:
    require_catalog()
    listing = get_json("/v1/models")
    openai_only = []
    both = []
    messages_only = []
    for model in listing["data"]:
        sb = model.get("switchboard") or {}
        if sb.get("auto"):
            continue
        reachable = tuple(sb.get("reachable_on") or ())
        row = (model["id"], sb.get("lane"), sb.get("wire"))
        if reachable == ("/v1/messages",):
            messages_only.append(row)
        elif "/v1/chat/completions" in reachable and "/v1/messages" in reachable:
            both.append(row)
        else:
            openai_only.append(row)

    print(f"reachable on both wires:          {len(both)}")
    print(f"reachable only on /v1/messages:   {len(messages_only)}  (Lane B)")
    print(f"other:                            {len(openai_only)}")
    if messages_only:
        print("Lane B examples:")
        for slug, lane, wire in messages_only[:6]:
            print(f"  {slug:40}  lane={lane}  wire={wire}")

    openai_call = post_json(
        "/v1/chat/completions",
        {
            "model": "auto:quality",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 128,
        },
    )
    print_call("OpenAI wire -- Lane B is infeasible, not merely worse", openai_call)

    anthropic_call = post_json(
        "/v1/messages",
        {
            "model": "auto:quality",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 128,
        },
    )
    print_call("Anthropic wire -- passthrough endpoints are now feasible", anthropic_call)

    if openai_call.headers and anthropic_call.headers:
        print(
            "\ncompare x-switchboard-lane / x-switchboard-model. "
            "quality mode on /v1/messages is allowed to pick a passthrough Claude; "
            "the same mode on /v1/chat/completions is not."
        )


if __name__ == "__main__":
    main()
