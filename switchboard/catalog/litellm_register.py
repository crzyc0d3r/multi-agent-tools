"""Register catalog endpoints with LiteLLM's model-management API.

catalog.sync writes Switchboard tables only. Completions 502 until the transport
has the same models. LiteLLM v1.97.0 with STORE_MODEL_IN_DB=True persists models
via the documented management routes (https://docs.litellm.ai/docs/proxy/model_management):

    POST /model/new      add
    GET  /model/info     list (keys masked)
    POST /model/update   change litellm_params / model_info
    POST /model/delete   body {"id": "..."} -- not used here

Auth: Authorization: Bearer $LITELLM_MASTER_KEY

Payload shape from that page (the only required field inside litellm_params is
`model`):

    {
      "model_name": "azure-gpt-4o",
      "litellm_params": {
        "model": "azure/gpt-4o",
        "api_key": "os.environ/AZURE_API_KEY"
      }
    }

`api_key` is the `os.environ/NAME` placeholder LiteLLM documents, never a raw
secret. Provider prefixes are the documented LiteLLM routes:

    openrouter/{id}              OPENROUTER_API_KEY
    vercel_ai_gateway/{id}       VERCEL_AI_GATEWAY_API_KEY
    anthropic/{id}               ANTHROPIC_API_KEY
    openai/{id}                  OPENAI_API_KEY
    groq/{id}                    GROQ_API_KEY
    xai/{id}                     XAI_API_KEY
    deepseek/{id}                DEEPSEEK_API_KEY
    gemini/{id}                  GEMINI_API_KEY

`model_name` is `provider_model_id` so the router's prepare() (which already
sends that id upstream) matches a LiteLLM row.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Iterable
from urllib.parse import urlparse

import httpx

from switchboard.config import settings
from switchboard.keys import PROVIDER_KEY_ENV, master_key, present

log = logging.getLogger("switchboard.catalog.litellm")

# Documented LiteLLM completion prefixes. Unknown providers are refused rather
# than guessed -- a wrong prefix silently 502s every call.
LITELLM_MODEL_PREFIX = {
    "openrouter": "openrouter",
    "vercel": "vercel_ai_gateway",
    "anthropic": "anthropic",
    "openai": "openai",
    "groq": "groq",
    "xai": "xai",
    "deepseek": "deepseek",
    "gemini": "gemini",
}

MODEL_NEW = "/model/new"
MODEL_INFO = "/model/info"
MODEL_UPDATE = "/model/update"

REGISTER_ENDPOINT = "POST /model/new"
LIST_ENDPOINT = "GET /model/info"


class RegisterError(RuntimeError):
    pass


def transport_root(base_url: str | None = None) -> str:
    raw = (base_url or settings.transport_base_url or "").strip()
    if not raw:
        raise RegisterError(
            "TRANSPORT_BASE_URL is unset. The register helper talks to LiteLLM "
            "at that URL (Compose default http://localhost:4001)."
        )
    return raw.rstrip("/")


def litellm_model_id(provider_slug: str, provider_model_id: str) -> str:
    """Map a catalog row to the LiteLLM `litellm_params.model` string.

    OpenRouter/Vercel ids are already `vendor/name`. Prefixes stack:
    `openrouter/anthropic/claude-3` is what LiteLLM documents.
    """
    prefix = LITELLM_MODEL_PREFIX.get(provider_slug)
    if not prefix:
        raise RegisterError(
            f"no documented LiteLLM prefix for provider {provider_slug!r}; "
            f"refusing to guess. Known: {sorted(LITELLM_MODEL_PREFIX)}"
        )
    pmid = (provider_model_id or "").strip()
    if not pmid:
        raise RegisterError("provider_model_id is empty; cannot register")
    if pmid.startswith(prefix + "/"):
        return pmid
    return f"{prefix}/{pmid}"


def build_model_new_payload(row: dict) -> dict[str, Any]:
    """Pure helper: catalog row -> POST /model/new body. No I/O, no secrets."""
    provider = row["provider"]
    pmid = row["provider_model_id"]
    key_env = PROVIDER_KEY_ENV.get(provider)
    if not key_env:
        raise RegisterError(
            f"no documented env key for provider {provider!r}; "
            f"cannot build a LiteLLM payload"
        )
    params: dict[str, Any] = {
        "model": litellm_model_id(provider, pmid),
        "api_key": f"os.environ/{key_env}",
    }
    info = {
        "switchboard_endpoint_id": row.get("id"),
        "switchboard_provider": provider,
        "switchboard_api_path": row.get("api_path"),
    }
    return {
        "model_name": pmid,
        "litellm_params": params,
        "model_info": {k: v for k, v in info.items() if v is not None},
    }


def existing_model_names(payload: Any) -> set[str]:
    """Parse GET /model/info. LiteLLM wraps the list in `data`."""
    if payload is None:
        return set()
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return set()
    names: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        name = item.get("model_name") or (item.get("model_info") or {}).get("id")
        if name:
            names.add(str(name))
    return names


def _client(base_url: str, key: str) -> httpx.Client:
    return httpx.Client(
        base_url=base_url,
        timeout=httpx.Timeout(connect=5.0, read=60.0, write=15.0, pool=5.0),
        headers={
            "authorization": f"Bearer {key}",
            "content-type": "application/json",
        },
    )


def list_registered(*, base_url: str | None = None, api_key: str | None = None) -> set[str]:
    root = transport_root(base_url)
    key = api_key or master_key()
    try:
        with _client(root, key) as c:
            r = c.get(MODEL_INFO)
    except httpx.TransportError as exc:
        raise RegisterError(
            f"cannot reach LiteLLM at {root} ({LIST_ENDPOINT}): {exc}. "
            f"Bring the transport up (`docker compose up -d transport`) first."
        ) from exc
    if r.status_code >= 400:
        raise RegisterError(
            f"{LIST_ENDPOINT} returned HTTP {r.status_code}. "
            f"STORE_MODEL_IN_DB must be True and the bearer must be LITELLM_MASTER_KEY."
        )
    try:
        body = r.json()
    except ValueError as exc:
        raise RegisterError(f"{LIST_ENDPOINT} returned non-JSON") from exc
    return existing_model_names(body)


def register_one(payload: dict, *, client: httpx.Client) -> dict:
    """POST /model/new. Returns a small status dict; never logs secrets."""
    r = client.post(MODEL_NEW, json=payload)
    if r.status_code < 400:
        return {"ok": True, "status": r.status_code, "model_name": payload["model_name"]}
    # Already-present is not a failure -- GET /model/info can race a previous sync.
    text = (r.text or "")[:300]
    if r.status_code in (400, 409) and "already" in text.lower():
        return {"ok": True, "status": r.status_code, "model_name": payload["model_name"],
                "skipped": "already_present"}
    return {"ok": False, "status": r.status_code, "model_name": payload["model_name"],
            "error": f"HTTP {r.status_code}"}


def catalog_rows_sql() -> str:
    return """
    SELECT e.id, e.provider_model_id, e.api_path, p.slug AS provider
    FROM endpoint e
    JOIN provider p ON p.id = e.provider_id
    WHERE e.enabled
    ORDER BY e.id
    """


def register_from_catalog(
    rows: Iterable[dict] | None = None,
    *,
    limit: int | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    skip_if_key_missing: bool = True,
) -> dict:
    """Register catalog endpoints. Does not send completions.

    `skip_if_key_missing`: still *builds* a payload with os.environ/KEY so a
    later key drop-in works, but records the provider as `key_absent` so nobody
    thinks the model will complete today.
    """
    if rows is None:
        from switchboard import db

        rows = db.fetchall(catalog_rows_sql())
    rows = list(rows)
    if limit is not None:
        rows = rows[:limit]

    root = transport_root(base_url)
    key = api_key or master_key()
    already = list_registered(base_url=root, api_key=key)

    stats: dict[str, Any] = {
        "endpoint": REGISTER_ENDPOINT,
        "transport": urlparse(root).netloc,
        "considered": len(rows),
        "registered": 0,
        "skipped_existing": 0,
        "skipped_unknown_provider": 0,
        "key_absent": [],
        "errors": [],
    }
    seen_keys: set[str] = set()

    try:
        with _client(root, key) as c:
            for row in rows:
                provider = row["provider"]
                if provider not in LITELLM_MODEL_PREFIX:
                    stats["skipped_unknown_provider"] += 1
                    continue
                key_env = PROVIDER_KEY_ENV.get(provider)
                if key_env and not present(key_env):
                    if key_env not in seen_keys:
                        stats["key_absent"].append(key_env)
                        seen_keys.add(key_env)
                    if skip_if_key_missing:
                        # Still register: LiteLLM reads os.environ at request time.
                        # The name is recorded so the operator knows completions
                        # will fail until that env var is filled.
                        pass
                try:
                    payload = build_model_new_payload(row)
                except RegisterError as exc:
                    stats["errors"].append(str(exc))
                    continue
                if payload["model_name"] in already:
                    stats["skipped_existing"] += 1
                    continue
                result = register_one(payload, client=c)
                if result.get("ok"):
                    stats["registered"] += 1
                    already.add(payload["model_name"])
                else:
                    stats["errors"].append(
                        f"{payload['model_name']}: {result.get('error')}"
                    )
    except httpx.TransportError as exc:
        raise RegisterError(
            f"cannot reach LiteLLM at {root} ({REGISTER_ENDPOINT}): {exc}"
        ) from exc

    if stats["key_absent"]:
        log.warning(
            "registered models whose provider env keys are empty: %s. "
            "Completions will fail until those keys are set. Values are never logged.",
            ", ".join(stats["key_absent"]),
        )
    return stats


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="switchboard.catalog.litellm_register")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap how many catalog rows to register (first slice)")
    args = ap.parse_args(argv)
    try:
        stats = register_from_catalog(limit=args.limit)
    except RegisterError as exc:
        log.error("%s", exc)
        return 2
    print(json.dumps(stats, indent=2))
    return 0 if not stats["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
