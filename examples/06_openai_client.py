"""A stock OpenAI SDK pointed at the router.

`extra_body` is how a typed client sends `switchboard` knobs without colliding
with the official schema. `extra_headers` carries X-Session-Id. The SDK reads
`id` / `object` / `created` / `owned_by` on /v1/models and ignores the rest.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import print_call, post_json, require_catalog, router_base


def via_httpx() -> None:
    call = post_json(
        "/v1/chat/completions",
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "Write a Python function named add."}],
            "max_tokens": 128,
            "switchboard": {"allowed_providers": ["openrouter", "vercel"]},
        },
        session_id="demo-openai-client",
    )
    print_call("httpx equivalent of the SDK call", call)


def via_sdk() -> None:
    from openai import OpenAI

    client = OpenAI(base_url=f"{router_base()}/v1", api_key="switchboard")
    print(f"OpenAI(base_url={router_base()}/v1)")
    models = client.models.list()
    print(f"models.list() returned {len(models.data)} ids (directives + endpoints)")

    try:
        completion = client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "Write a Python function named add."}],
            max_tokens=128,
            extra_headers={"X-Session-Id": "demo-openai-client"},
            extra_body={"switchboard": {"allowed_providers": ["openrouter", "vercel"]}},
        )
    except Exception as exc:  # noqa: BLE001 -- SDK wraps the 502 when transport has no keys
        print(f"completion raised (expected without provider keys): {type(exc).__name__}: {exc}")
        via_httpx()
        return
    print(f"chose model hint on the object: {completion.model}")
    print(f"text: {(completion.choices[0].message.content or '')[:160]!r}")


def main() -> None:
    require_catalog()
    try:
        import openai  # noqa: F401
    except ImportError:
        print("openai package not installed; showing the httpx shape the SDK would send.")
        print("optional:  pip install openai")
        via_httpx()
        return
    via_sdk()


if __name__ == "__main__":
    main()
