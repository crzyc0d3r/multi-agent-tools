"""Section 12 items that do not need a catalog sweep.

Settled elsewhere (do not re-claim here):
  * halfvec(3072) HNSW builds; vector(3072) does not
  * unmatched partition insert is a hard error

This module covers the cheap remainder:

  * stream_options.include_usage through the proxy (launch blocker)
  * thinking.display request shape / optional live call
  * live catalog JSON for the unauthenticated sources
  * Apache AGE allowlist check against the local Postgres

The CoT-tier kill test is NOT here. It waits on T0 plus a self-hosted endpoint
you can swap mid-stream. Do not treat a green run of this script as that result.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from switchboard.catalog.sources import fetch, parse_openrouter, parse_vercel
from switchboard.harness.transport_call import complete, transport_v1
from switchboard.keys import MissingKey, eval_key, present

TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=15.0, pool=5.0)


def sse_usage_present(chunks: list[str]) -> bool:
    """True if any SSE data payload carries a usage block with token counts."""
    for raw in chunks:
        line = raw.strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        usage = payload.get("usage") or {}
        if usage.get("prompt_tokens") or usage.get("completion_tokens") or usage.get("total_tokens"):
            return True
        if usage.get("input_tokens") or usage.get("output_tokens"):
            return True
    return False


def thinking_display_body(messages: list[dict] | None = None) -> dict:
    """The request the router would send after prepare() for a reasoning model."""
    return {
        "model": "claude-placeholder",
        "messages": messages or [{"role": "user", "content": "hi"}],
        "thinking": {"type": "adaptive", "display": "summarized"},
        "max_tokens": 64,
    }


def stream_include_usage_body(model: str) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the word ok."}],
        "max_tokens": 8,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def smoke_catalog_json(*, live: bool = False) -> dict[str, Any]:
    """OpenRouter and Vercel need no keys. Live is opt-in so pytest stays offline."""
    if not live:
        return {"ran": False, "reason": "pass --live to fetch OpenRouter/Vercel"}
    out: dict[str, Any] = {"ran": True, "sources": {}}
    for source, parser in (("openrouter", parse_openrouter), ("vercel", parse_vercel)):
        raw = fetch(source)
        rows = parser(raw) if raw.http_status < 400 else []
        out["sources"][source] = {
            "http_status": raw.http_status,
            "rows": len(rows),
            "payload_sha": raw.sha,
        }
    return out


def smoke_stream_usage(*, model: str | None = None, live: bool = False) -> dict[str, Any]:
    if not live:
        return {"ran": False, "reason": "pass --live and a registered model"}
    try:
        key = eval_key()
        root = transport_v1()
    except (MissingKey, Exception) as exc:
        return {"ran": False, "reason": str(exc)}
    if not model:
        return {"ran": False, "reason": "pass --model <provider_model_id> registered in LiteLLM"}
    body = stream_include_usage_body(model)
    chunks: list[str] = []
    try:
        with httpx.Client(timeout=TIMEOUT) as c:
            with c.stream(
                "POST", f"{root}/v1/chat/completions",
                json=body,
                headers={"authorization": f"Bearer {key}", "content-type": "application/json"},
            ) as r:
                status = r.status_code
                for line in r.iter_lines():
                    if line:
                        chunks.append(line)
    except httpx.TransportError as exc:
        return {"ran": True, "ok": False, "error": str(exc)}
    return {
        "ran": True,
        "http_status": status,
        "include_usage_survived": sse_usage_present(chunks),
        "chunks": len(chunks),
    }


def smoke_thinking_display(*, live: bool = False, model: str | None = None) -> dict[str, Any]:
    body = thinking_display_body()
    if not live:
        return {"ran": False, "request": body, "reason": "shape only; pass --live --model to send"}
    if not present("ANTHROPIC_API_KEY") and not present("OPENROUTER_API_KEY"):
        return {"ran": False, "request": body,
                "reason": "ANTHROPIC_API_KEY and OPENROUTER_API_KEY are empty"}
    if not model:
        return {"ran": False, "request": body, "reason": "pass --model"}
    body["model"] = model
    try:
        row = complete(model=model, messages=body["messages"], extra={"thinking": body["thinking"]})
    except Exception as exc:  # noqa: BLE001
        return {"ran": True, "ok": False, "error": str(exc), "request": body}
    thinking = None
    resp = row.get("response") or {}
    msg = ((resp.get("choices") or [{}])[0].get("message") or {})
    thinking = msg.get("thinking") or msg.get("reasoning") or resp.get("thinking")
    return {
        "ran": True,
        "http_status": row.get("http_status"),
        "thinking_field_present": thinking is not None,
        "error": row.get("error"),
    }


def smoke_apache_age(*, dsn: str | None = None) -> dict[str, Any]:
    """Two-minute allowlist check. Self-hosted Postgres: try CREATE EXTENSION."""
    try:
        import psycopg
    except ImportError:
        return {"ran": False, "reason": "psycopg not installed"}
    target = dsn or os.environ.get("SWITCHBOARD_DSN")
    if not target:
        return {"ran": False, "reason": "SWITCHBOARD_DSN unset"}
    try:
        with psycopg.connect(target) as conn, conn.cursor() as cur:
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'age'")
            installed = cur.fetchone() is not None
            cur.execute(
                "SELECT name FROM pg_available_extensions WHERE name = 'age'"
            )
            available = cur.fetchone() is not None
        return {"ran": True, "installed": installed, "available": available}
    except Exception as exc:  # noqa: BLE001
        return {"ran": True, "ok": False, "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="switchboard.harness.smokes")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--model", default=None, help="LiteLLM model_name / provider_model_id")
    args = ap.parse_args(argv)
    report = {
        "settled_elsewhere": [
            "halfvec(3072) HNSW builds; vector(3072) does not",
            "unmatched partition insert is a hard error",
        ],
        "not_this_script": [
            "CoT-tier kill test -- needs T0 plus a self-hosted endpoint you can swap",
        ],
        "catalog_json": smoke_catalog_json(live=args.live),
        "stream_include_usage": smoke_stream_usage(model=args.model, live=args.live),
        "thinking_display": smoke_thinking_display(live=args.live, model=args.model),
        "apache_age": smoke_apache_age(),
    }
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
