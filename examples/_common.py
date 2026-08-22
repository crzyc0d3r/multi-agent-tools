"""Shared plumbing for the live samples. Offline sample 00 does not import this.

The router writes `route_decision` *before* it talks to LiteLLM. Completions
need provider keys; the routing decision does not. A 502 from transport is
therefore a normal first-day outcome -- look at the headers if they arrived,
otherwise at the newest `route_decision` row.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parents[1]
SB_HEADERS = (
    "x-switchboard-model",
    "x-switchboard-endpoint-id",
    "x-switchboard-provider",
    "x-switchboard-lane",
    "x-switchboard-reason",
    "x-switchboard-policy",
    "x-switchboard-fit",
    "x-switchboard-task",
    "x-switchboard-tie-broken-on",
    "x-switchboard-decide-ms",
    "x-switchboard-request-id",
)


def load_dotenv(path: Path | None = None) -> None:
    env = path or ROOT / ".env"
    if not env.is_file():
        return
    for raw in env.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


load_dotenv()


def _constructed_dsn() -> str:
    user = os.environ.get("POSTGRES_USER", "switchboard")
    password = quote(os.environ.get("POSTGRES_PASSWORD", ""), safe="")
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5439")
    db = os.environ.get("POSTGRES_DB", "switchboard")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


# Host-side scripts talk to Compose on POSTGRES_PORT (default 5439). config.py
# defaults to 5433, so we pin SWITCHBOARD_DSN before anything imports Settings.
if not os.environ.get("SWITCHBOARD_DSN"):
    os.environ["SWITCHBOARD_DSN"] = _constructed_dsn()


def router_base() -> str:
    explicit = os.environ.get("SWITCHBOARD_ROUTER_URL")
    if explicit:
        return explicit.rstrip("/")
    port = os.environ.get("ROUTER_PORT", "4000")
    return f"http://localhost:{port}"


def dsn() -> str:
    return os.environ.get("SWITCHBOARD_DSN") or _constructed_dsn()


@dataclass
class Call:
    path: str
    status: int
    headers: dict[str, str]
    body: Any
    note: str = ""


def _sb_headers(response: httpx.Response) -> dict[str, str]:
    return {k: response.headers[k] for k in SB_HEADERS if k in response.headers}


def latest_decision() -> dict[str, Any] | None:
    """Door 1 row written before the upstream call. Used when a 502 ate the headers."""
    from switchboard import db

    return db.fetchone(
        """
        SELECT rd.request_id, rd.auto_mode, rd.task_type_id, rd.difficulty,
               rd.reason, rd.decide_ms, rd.propensity, rd.tie_broken_on,
               rd.policy_version, rd.fit_id,
               m.slug AS model, p.slug AS provider, e.lane::text AS lane,
               e.id AS endpoint_id
        FROM route_decision rd
        JOIN endpoint e ON e.id = rd.chosen_endpoint_id
        JOIN model m ON m.id = e.model_id
        JOIN provider p ON p.id = e.provider_id
        ORDER BY rd.at DESC
        LIMIT 1
        """
    )


def _headers_from_row(row: dict[str, Any]) -> dict[str, str]:
    out = {
        "x-switchboard-model": str(row.get("model") or ""),
        "x-switchboard-endpoint-id": str(row.get("endpoint_id") or ""),
        "x-switchboard-provider": str(row.get("provider") or ""),
        "x-switchboard-lane": str(row.get("lane") or ""),
        "x-switchboard-reason": str(row.get("reason") or ""),
        "x-switchboard-policy": str(row.get("policy_version") or ""),
        "x-switchboard-request-id": str(row.get("request_id") or ""),
    }
    if row.get("fit_id"):
        out["x-switchboard-fit"] = str(row["fit_id"])
    if row.get("task_type_id") is not None:
        out["x-switchboard-task"] = f"{row['task_type_id']}/{row.get('difficulty')}"
    if row.get("tie_broken_on"):
        out["x-switchboard-tie-broken-on"] = str(row["tie_broken_on"])
    if row.get("decide_ms") is not None:
        out["x-switchboard-decide-ms"] = f"{float(row['decide_ms']):.2f}"
    return {k: v for k, v in out.items() if v}


def post_json(
    path: str,
    body: dict[str, Any],
    *,
    session_id: str | None = None,
    timeout: float = 30.0,
) -> Call:
    headers = {"content-type": "application/json"}
    if session_id:
        headers["X-Session-Id"] = session_id
    try:
        response = httpx.post(
            f"{router_base()}{path}",
            headers=headers,
            json=body,
            timeout=timeout,
        )
    except httpx.ConnectError as exc:
        raise SystemExit(
            f"cannot reach {router_base()}{path}: {exc}\n"
            "bring the data plane up first:\n"
            "  docker compose up -d db migrate transport router"
        ) from exc

    sb = _sb_headers(response)
    note = ""
    if not sb and response.status_code >= 400:
        try:
            row = latest_decision()
        except Exception:  # noqa: BLE001 -- sample helper; DB may not be configured
            row = None
        if row:
            sb = _headers_from_row(row)
            note = "headers missing on the error response; decision read from route_decision"
    try:
        payload = response.json()
    except ValueError:
        payload = response.text
    return Call(path, response.status_code, sb, payload, note)


def get_json(path: str) -> Any:
    try:
        response = httpx.get(f"{router_base()}{path}", timeout=10.0)
    except httpx.ConnectError as exc:
        raise SystemExit(
            f"cannot reach {router_base()}{path}: {exc}\n"
            "bring the data plane up first:\n"
            "  docker compose up -d db migrate transport router"
        ) from exc
    response.raise_for_status()
    return response.json()


def print_call(title: str, call: Call) -> None:
    print(f"\n== {title} ==")
    print(f"  {call.status} {call.path}")
    if call.note:
        print(f"  note: {call.note}")
    if call.headers:
        width = max(len(k) for k in call.headers)
        for key, value in call.headers.items():
            print(f"  {key:<{width}}  {value}")
    else:
        print("  (no switchboard headers -- catalog empty or request never reached _decide)")
    if isinstance(call.body, dict) and "error" in call.body:
        err = call.body["error"]
        print(f"  error.type    {err.get('type')}")
        print(f"  error.code    {err.get('code')}")
        print(f"  error.message {err.get('message')}")
        if err.get("eliminated"):
            print(f"  eliminated    {err['eliminated']}")
    elif isinstance(call.body, dict) and call.body.get("choices"):
        content = (call.body["choices"][0].get("message") or {}).get("content")
        preview = (content or "")[:160].replace("\n", " ")
        print(f"  completion    {preview!r}")
    elif isinstance(call.body, dict) and call.body.get("content"):
        print(f"  anthropic     {str(call.body.get('content'))[:160]!r}")


def require_catalog() -> int:
    from switchboard import db

    row = db.fetchone("SELECT count(*) AS n FROM endpoint WHERE enabled")
    n = int(row["n"]) if row else 0
    if n == 0:
        raise SystemExit(
            "catalog is empty. populate it (OpenRouter and Vercel need no keys):\n"
            "  python -m switchboard.catalog.sync"
        )
    return n


def dump(value: Any) -> str:
    return json.dumps(value, default=str, indent=2)
