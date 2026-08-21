"""Dispatch to the transport (LiteLLM), and the streaming traps.

Decision #3's payoff lives here: because LiteLLM sits DOWNSTREAM, this module
proxies an already-OpenAI-shaped stream and never has to implement a provider
stream state machine -- the highest-risk code path in the whole build.

What it does still have to get right is the set of traps in section 10, each of
which silently produces wrong data rather than an error.
"""

from __future__ import annotations

import json
from typing import AsyncIterator

import httpx
from fastapi import Request

from switchboard.config import settings
from switchboard.router.errors import PolicyRefusal, UpstreamError
from switchboard.router.types import Endpoint

# Long thinking phases emit nothing for a minute or more, so an idle timeout must
# be generous while a CONNECT timeout stays short -- one is a working model, the
# other is a broken socket, and a single timeout number conflates them.
TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0)

_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=settings.transport_base_url,
            timeout=TIMEOUT,
            headers={"authorization": f"Bearer {settings.transport_api_key}"},
        )
    return _client


def prepare(e: Endpoint, body: dict) -> dict:
    """Strip what this endpoint would reject, and pin what it must be told.

    temperature / top_p / top_k now return a 400 on Claude 4.7+. A router that
    normalizes an OpenAI-style request -- which routinely carries temperature --
    into an Anthropic request MUST strip these, or every call to a current Claude
    model fails. This is not an optimisation.
    """
    out = dict(body)
    out["model"] = e.provider_model_id
    stripped = []

    for param, supported in (("temperature", e.caps.temperature), ("top_p", e.caps.top_p),
                             ("top_k", e.caps.top_p), ("reasoning_effort", e.caps.reasoning_effort)):
        if param in out and not supported:
            out.pop(param)
            stripped.append(param)

    if out.get("stream"):
        # Without this, verified end to end, a streamed request cannot be costed or
        # scored -- which silently excludes ALL streaming traffic from the index.
        # A launch blocker, not a nice-to-have.
        so = dict(out.get("stream_options") or {})
        so["include_usage"] = True
        out["stream_options"] = so

    # thinking.display now defaults to "omitted" on the current frontier Claudes.
    # Without asking for it explicitly we persist EMPTY thinking fields for exactly
    # the models we most want to watch for drift.
    if e.caps.reasoning_budget or e.caps.reasoning_effort:
        thinking = dict(out.get("thinking") or {})
        thinking.setdefault("type", "adaptive")
        thinking.setdefault("display", "summarized")
        out["thinking"] = thinking

    if stripped:
        out.setdefault("switchboard_meta", {})["stripped_params"] = stripped
    out.pop("switchboard", None)
    return out


def _raise_for_upstream(resp: httpx.Response, payload: dict) -> None:
    err = (payload or {}).get("error") or {}
    msg = err.get("message") or f"upstream returned {resp.status_code}"
    # A policy refusal is NOT retried elsewhere: silently failing it over to
    # another provider is policy laundering, a ToS risk, and it corrupts the eval
    # by recording a refusal as a success on a different endpoint.
    if resp.status_code == 400 and err.get("code") in ("content_policy_violation", "content_filter"):
        raise PolicyRefusal(msg, code="policy_refusal")
    raise UpstreamError(msg, status_code=502 if resp.status_code >= 500 else resp.status_code)


async def _post(path: str, e: Endpoint, body: dict) -> dict:
    try:
        resp = await client().post(path, json=prepare(e, body))
    except httpx.TimeoutException as exc:
        # Distinguished from a connect failure on purpose: a timeout may have
        # been BILLED upstream, a refused connection cannot have been.
        raise UpstreamError(
            f"upstream timed out contacting {e.provider}: {exc}",
            code="upstream_timeout", status_code=504,
        ) from exc
    except httpx.TransportError as exc:
        # The transport being down is OUR failure, not the caller's request being
        # wrong -- so it is a 502 naming the hop, not a bare 500 saying "internal
        # error", which tells an operator nothing about which hop broke.
        raise UpstreamError(
            f"cannot reach transport at {settings.transport_base_url}: {exc}",
            code="transport_unreachable", status_code=502,
        ) from exc

    try:
        payload = resp.json()
    except ValueError as exc:
        raise UpstreamError(
            f"upstream returned non-JSON ({resp.status_code})", code="upstream_malformed"
        ) from exc

    if resp.status_code >= 400:
        _raise_for_upstream(resp, payload)
    return payload


async def complete_openai(e: Endpoint, body: dict) -> dict:
    return await _post("/v1/chat/completions", e, body)


async def complete_passthrough(e: Endpoint, body: dict) -> dict:
    """Lane B: verbatim. The response shape is Anthropic's and is NOT translated;
    the caller reached this via /v1/messages and asked for exactly that."""
    return await _post(f"/{e.provider}/v1/messages", e, body)


async def _proxy_stream(path: str, e: Endpoint, body: dict, request: Request) -> AsyncIterator[bytes]:
    """Byte-for-byte relay with two things most implementations miss.

    1. CANCELLATION PROPAGATION. FastAPI's async generators only cancel at an
       `await`, so a client disconnect that is not explicitly wired through leaves
       the upstream generating tokens nobody will read -- a pure cost leak, billed
       in full. `request.is_disconnected()` is checked every chunk and closing the
       upstream response is what actually stops the meter.
    2. MID-STREAM ERRORS THAT LOOK LIKE SUCCESS. OpenRouter delivers mid-stream
       rate limits as an SSE event carrying finish_reason: "error", NOT as an HTTP
       429 -- a client that only checks status codes counts them as successes and
       poisons the index with a phantom completion.
    """
    try:
        async with client().stream("POST", path, json=prepare(e, body)) as resp:
            if resp.status_code >= 400:
                raw = await resp.aread()
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {}
                _raise_for_upstream(resp, payload)

            async for chunk in resp.aiter_bytes():
                if await request.is_disconnected():
                    await resp.aclose()
                    return
                yield chunk
    except httpx.TransportError as exc:
        # Only reachable before the first byte is yielded: once bytes are on the
        # wire the status line is already sent and an exception here can no longer
        # become an error response. That asymmetry is exactly why a mid-stream
        # error cannot be retried transparently.
        raise UpstreamError(
            f"cannot reach transport at {settings.transport_base_url}: {exc}",
            code="transport_unreachable", status_code=502,
        ) from exc


async def stream_openai(e: Endpoint, body: dict, request: Request) -> AsyncIterator[bytes]:
    async for chunk in _proxy_stream("/v1/chat/completions", e, body, request):
        yield chunk


async def stream_passthrough(e: Endpoint, body: dict, request: Request) -> AsyncIterator[bytes]:
    async for chunk in _proxy_stream(f"/{e.provider}/v1/messages", e, body, request):
        yield chunk


def sse_carries_error(event_data: str) -> bool:
    """Trap 2 above, as a predicate the outcome writer can call.

    Checked on the recorded stream rather than in the relay: the relay must stay
    byte-for-byte, but the index must not count an errored stream as a success.
    """
    try:
        payload = json.loads(event_data)
    except ValueError:
        return False
    for choice in payload.get("choices") or ():
        if choice.get("finish_reason") == "error":
            return True
    return bool(payload.get("error"))
