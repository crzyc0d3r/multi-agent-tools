"""The router service. DATA PLANE.

Two endpoints, one per wire format -- section 2's Option A, taken deliberately:

    /v1/chat/completions   OpenAI shape, Lane A only (normalized)
    /v1/messages           Anthropic shape, Lane A or B (passthrough allowed)

The "one endpoint" story in section 5 takes an asterisk here, and that asterisk is
the whole point: a client that called the OpenAI endpoint can NEVER be silently
handed Lane B bytes it cannot parse -- named SSE events instead of anonymous
`data:` frames, usage split across message_start/message_delta and cumulative,
and seven stop_reason values against OpenAI's five including `pause_turn`, which
has no honest OpenAI equivalent at all.

Option B (translating Anthropic to OpenAI in the router) was rejected: it is
precisely the stream state machine Decision #3 exists to avoid, back on the
critical path.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from switchboard import db
from switchboard.config import AUTO_MODES, settings
from switchboard.router import decisions as dec
from switchboard.router import transport
from switchboard.router.classify import lexical_classifier
from switchboard.router.errors import InvalidRequestError, install_error_handlers
from switchboard.router.index import IndexCache
from switchboard.router.stages import route
from switchboard.router.types import Decision, Endpoint, RequestFeatures

app = FastAPI(title="Switchboard", version="0.1.0", docs_url=None, redoc_url=None)

# BEFORE any route handler. FastAPI's default {"detail": ...} breaks every OpenAI
# SDK, and clients discover capabilities by parsing failures -- which makes a
# spec-exact envelope load-bearing rather than cosmetic.
install_error_handlers(app)

index_cache = IndexCache(ttl_s=30.0)
classifier = lexical_classifier


# --- request feature extraction ---------------------------------------------


def _count_tokens(messages: list[dict]) -> int:
    """Pre-dispatch estimate. Deliberately crude and deliberately CONSERVATIVE.

    It feeds the context filter and the cost estimate, and both fail worse when
    the estimate is low: an under-estimate routes to an endpoint that then 400s
    on context, and it under-prices a request that may be sitting just under a
    repricing cliff. A real tokenizer per family replaces this; until then, over-
    estimating is the safe direction.
    """
    chars = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    chars += len(part.get("text", "") or "")
                    # An image part costs far more than its JSON. A flat floor is
                    # wrong but is much less wrong than counting it as ~0.
                    if part.get("type") in ("image", "image_url"):
                        chars += 4_000
    return max(1, chars // 3)


def _text_of(messages: list[dict]) -> str:
    parts = []
    for m in messages[-4:]:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(p.get("text", "") for p in c if isinstance(p, dict))
    return "\n".join(parts)[:8_000]


def _has_images(messages: list[dict]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image", "image_url"):
                    return True
    return False


def _features(body: dict, *, session_id: str, accepts_anthropic: bool) -> RequestFeatures:
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise InvalidRequestError("messages must be a non-empty array", param="messages")

    rf = body.get("response_format") or {}
    schema = bool(rf) and rf.get("type") in ("json_object", "json_schema")
    strict = bool(rf.get("json_schema", {}).get("strict")) if isinstance(rf, dict) else False

    # Per-request knobs, namespaced so they cannot collide with a future OpenAI
    # field of the same name.
    sb = body.get("switchboard") or {}
    max_usd = sb.get("max_usd")

    return RequestFeatures(
        session_id=session_id,
        model=body.get("model") or "auto",
        prompt_tokens=_count_tokens(messages),
        max_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024),
        tools=bool(body.get("tools")),
        parallel_tools=bool(body.get("parallel_tool_calls")),
        schema=schema,
        strict_schema=strict,
        images=_has_images(messages),
        streaming=bool(body.get("stream")),
        zdr=bool(sb.get("zdr")),
        accepts_anthropic=accepts_anthropic,
        allowed_providers=tuple(sb["allowed_providers"]) if sb.get("allowed_providers") else None,
        max_usd=Decimal(str(max_usd)) if max_usd is not None else None,
        quality_floor=sb.get("quality_floor"),
        latency_budget_ms=sb.get("latency_budget_ms"),
        text=_text_of(messages),
    )


# --- session stickiness ------------------------------------------------------


def _pinned(view, session_id: str) -> Endpoint | None:
    row = db.fetchone(
        "SELECT endpoint_id FROM session_pin WHERE session_id = %s AND expires_at > now()",
        (session_id,),
    )
    return view.by_id(row["endpoint_id"]) if row else None


def _pin(session_id: str, endpoint_id: int, ttl_s: int) -> None:
    db.execute(
        """INSERT INTO session_pin (session_id, endpoint_id, expires_at)
           VALUES (%s, %s, %s)
           ON CONFLICT (session_id) DO UPDATE
             SET endpoint_id = EXCLUDED.endpoint_id, expires_at = EXCLUDED.expires_at""",
        (session_id, endpoint_id, datetime.now(timezone.utc) + timedelta(seconds=ttl_s)),
    )


# --- the decision, shared by both wire formats -------------------------------


def _decide(body: dict, session_id: str, accepts_anthropic: bool) -> tuple[Decision, RequestFeatures]:
    t0 = time.perf_counter()
    view = index_cache.get()
    req = _features(body, session_id=session_id, accepts_anthropic=accepts_anthropic)

    d = route(
        req,
        view.endpoints,
        view.policy,
        view.cell,
        classifier,
        pinned=_pinned(view, session_id) if req.model in AUTO_MODES else None,
        fit_id=view.fit_id,
    )
    # Measured, not asserted. The 25ms budget is a claim this column can falsify.
    d = Decision(**{**d.__dict__, "decide_ms": (time.perf_counter() - t0) * 1000})

    if req.model in AUTO_MODES and d.reason != "sticky":
        _pin(session_id, d.endpoint.id, view.policy.session_ttl_s)
    return d, req


def _headers(d: Decision, request_id: str) -> dict[str, str]:
    """The response headers report the model actually chosen, the fit version, and
    the reason -- so a caller can attribute a bad answer without reading our logs."""
    h = {
        "x-switchboard-model": d.endpoint.model_slug,
        "x-switchboard-endpoint-id": str(d.endpoint.id),
        "x-switchboard-provider": d.endpoint.provider,
        "x-switchboard-lane": d.endpoint.lane,
        "x-switchboard-reason": d.reason,
        "x-switchboard-policy": d.policy_version or "v1",
        "x-switchboard-request-id": request_id,
    }
    if d.fit_id:
        h["x-switchboard-fit"] = d.fit_id
    if d.task_type_id:
        h["x-switchboard-task"] = f"{d.task_type_id}/{d.difficulty}"
    if d.tie_broken_on:
        h["x-switchboard-tie-broken-on"] = d.tie_broken_on
    if d.decide_ms is not None:
        h["x-switchboard-decide-ms"] = f"{d.decide_ms:.2f}"
    return h


# --- endpoints ---------------------------------------------------------------


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    x_session_id: str | None = Header(default=None),
):
    """Lane A only. A caller here speaks OpenAI shape, so any passthrough-only
    endpoint is INFEASIBLE for this request and is eliminated in stage 2."""
    body = await request.json()
    request_id = dec.new_request_id()
    session_id = dec.session_uuid(x_session_id)

    d, req = _decide(body, session_id, accepts_anthropic=False)
    dec.write_decision(d, request_id=request_id, session_id=session_id)

    if req.streaming:
        return StreamingResponse(
            transport.stream_openai(d.endpoint, body, request),
            media_type="text/event-stream",
            headers=_headers(d, request_id),
        )
    upstream = await transport.complete_openai(d.endpoint, body)
    return JSONResponse(upstream, headers=_headers(d, request_id))


@app.post("/v1/messages")
async def anthropic_messages(
    request: Request,
    x_session_id: str | None = Header(default=None),
):
    """Lane B is reachable ONLY here. Clients that want native Claude features
    speak Anthropic shape and get verbatim passthrough; everyone else uses
    /v1/chat/completions and never sees it."""
    body = await request.json()
    request_id = dec.new_request_id()
    session_id = dec.session_uuid(x_session_id)

    d, req = _decide(body, session_id, accepts_anthropic=True)
    dec.write_decision(d, request_id=request_id, session_id=session_id)

    if req.streaming:
        return StreamingResponse(
            transport.stream_passthrough(d.endpoint, body, request),
            media_type="text/event-stream",
            headers=_headers(d, request_id),
        )
    upstream = await transport.complete_passthrough(d.endpoint, body)
    return JSONResponse(upstream, headers=_headers(d, request_id))


@app.get("/v1/models")
async def list_models():
    """Spec-clean, with OpenRouter-style ADDITIVE capability fields.

    The OpenAI shape carries five fields and none describe what a model can do, so
    the extra keys are added alongside rather than instead: a stock SDK reads
    `id`/`object`/`created`/`owned_by` and ignores the rest, while a client that
    knows about them can filter without sending a probe request and parsing the
    failure.
    """
    view = index_cache.get()
    data: list[dict[str, Any]] = [
        {"id": m, "object": "model", "created": 0, "owned_by": "switchboard",
         "switchboard": {"auto": True, "description": f"router directive: {m}"}}
        for m in AUTO_MODES
    ]
    for e in view.endpoints:
        data.append({
            "id": e.model_slug,
            "object": "model",
            "created": 0,
            "owned_by": e.provider,
            "context_length": e.ctx_in,
            "max_completion_tokens": e.max_out,
            "supported_parameters": sorted(
                k for k, v in {
                    "tools": e.caps.tools, "response_format": e.caps.json,
                    "temperature": e.caps.temperature, "top_p": e.caps.top_p,
                    "reasoning_effort": e.caps.reasoning_effort,
                    "stream": e.caps.streaming,
                }.items() if v
            ),
            "switchboard": {
                "endpoint_id": e.id, "lane": e.lane, "wire": e.wire,
                "quantization": e.quantization, "zdr": e.zdr,
                "no_training": e.no_training, "state": e.state,
                "circuit": e.circuit, "tier": e.tier, "family": e.family,
                # Lane B endpoints are only reachable on /v1/messages. Saying so
                # here is cheaper than letting a client discover it by failing.
                "reachable_on": ("/v1/messages",) if e.lane == "passthrough"
                                else ("/v1/chat/completions", "/v1/messages"),
            },
        })
    return {"object": "list", "data": data}


@app.get("/health")
async def health():
    try:
        db.fetchone("SELECT 1 AS ok")
        view = index_cache.get()
        return {
            "status": "ok",
            "endpoints": len(view.endpoints),
            "fit_id": view.fit_id,
            "cells": len(view.cells),
            "policy": view.policy.version,
            # An empty index is NOT unhealthy: the static tier table is the primary
            # path, so the router is fully functional before any sweep has run.
            "index": "live" if view.fit_id else "static_tier_only",
        }
    except Exception as exc:  # noqa: BLE001 -- health must report, not raise
        return JSONResponse({"status": "degraded", "detail": str(exc)}, status_code=503)


@app.get("/")
async def root():
    return Response(status_code=204)
