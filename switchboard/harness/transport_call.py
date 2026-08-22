"""One chat completion against the LiteLLM transport.

The smallest real dispatch path: POST /v1/chat/completions with the eval key.
inspect_ai is wired separately; this is what we use when inspect_ai is not
importable, and what the first-slice tests can exercise with a fake client.

A missing eval key or an empty TRANSPORT_BASE_URL raises. A 502 is returned as
a writer row, not swallowed.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import httpx

from switchboard.config import settings
from switchboard.keys import eval_key

TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=5.0)


class TransportConfigError(RuntimeError):
    pass


def transport_v1(base_url: str | None = None) -> str:
    raw = (base_url or settings.transport_base_url or "").strip()
    if not raw:
        raise TransportConfigError(
            "TRANSPORT_BASE_URL is unset. The harness talks to LiteLLM there "
            "(Compose: http://transport:4001, host: http://localhost:4001)."
        )
    return raw.rstrip("/")


def complete(
    *,
    model: str,
    messages: list[dict],
    max_tokens: int = 256,
    base_url: str | None = None,
    api_key: str | None = None,
    extra: dict | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """POST /v1/chat/completions. Returns a writer-shaped dict, not a raise-on-4xx."""
    root = transport_v1(base_url)
    key = api_key if api_key is not None else eval_key()
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if extra:
        body.update(extra)
    headers = {"authorization": f"Bearer {key}", "content-type": "application/json"}
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    own = client is None
    c = client or httpx.Client(timeout=TIMEOUT)
    try:
        r = c.post(f"{root}/v1/chat/completions", json=body, headers=headers)
    except httpx.TimeoutException as exc:
        return {
            "error": f"transport timed out: {exc}",
            "http_status": 504,
            "started_at": started,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "response": {},
        }
    except httpx.TransportError as exc:
        return {
            "error": f"cannot reach transport at {root}: {exc}",
            "started_at": started,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "response": {},
        }
    finally:
        if own:
            c.close()

    latency = int((time.perf_counter() - t0) * 1000)
    try:
        payload = r.json()
    except ValueError:
        payload = {}
    row: dict[str, Any] = {
        "started_at": started,
        "latency_ms": latency,
        "response": payload if r.status_code < 400 else {},
        "http_status": r.status_code,
    }
    if r.status_code >= 400:
        row["error"] = (payload.get("error") or {}).get("message") or f"HTTP {r.status_code}"
        row["error_body"] = payload
        row["headers"] = {k.lower(): v for k, v in r.headers.items()}
    return row
