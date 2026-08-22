"""Env-key presence without ever printing values.

Provider keys live in `.env` / a secret manager. A missing key is a loud failure
at the call site that needs it, not a silent empty string that becomes a 401
nobody can attribute. Presence checks return booleans and names only.
"""

from __future__ import annotations

import os
from typing import Iterable


class MissingKey(RuntimeError):
    """A required env var is unset or blank. The message names the var, never the value."""


def present(name: str, environ: dict[str, str] | None = None) -> bool:
    env = environ if environ is not None else os.environ
    return bool((env.get(name) or "").strip())


def require(name: str, *, why: str, environ: dict[str, str] | None = None) -> str:
    """Return the value if set, or raise without echoing it."""
    env = environ if environ is not None else os.environ
    value = (env.get(name) or "").strip()
    if not value:
        raise MissingKey(
            f"{name} is unset or empty. {why} "
            f"Copy .env.example to .env and fill this value; do not commit it."
        )
    return value


def missing_named(names: Iterable[str], environ: dict[str, str] | None = None) -> list[str]:
    return [n for n in names if not present(n, environ)]


# LiteLLM documented env names for the providers Switchboard actually catalogs.
# vercel uses VERCEL_AI_GATEWAY_API_KEY on the LiteLLM vercel_ai_gateway/ route
# (https://docs.litellm.ai/docs/providers/vercel_ai_gateway). Catalog *listing*
# for Vercel needs no key; completions through the transport do.
PROVIDER_KEY_ENV = {
    "openrouter": "OPENROUTER_API_KEY",
    "vercel": "VERCEL_AI_GATEWAY_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "xai": "XAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def provider_key_env(provider_slug: str) -> str | None:
    return PROVIDER_KEY_ENV.get(provider_slug)


def eval_key(*, environ: dict[str, str] | None = None) -> str:
    """Harness traffic uses the eval virtual key, never the master key.

    Compose sets TRANSPORT_API_KEY from LITELLM_EVAL_KEY. On the host either
    name is accepted; they must not be the same string as LITELLM_MASTER_KEY.
    """
    env = environ if environ is not None else os.environ
    key = (env.get("TRANSPORT_API_KEY") or env.get("LITELLM_EVAL_KEY") or "").strip()
    if not key:
        raise MissingKey(
            "LITELLM_EVAL_KEY (or TRANSPORT_API_KEY) is unset. The harness must "
            "use a separate virtual key from production; see .env.example."
        )
    master = (env.get("LITELLM_MASTER_KEY") or "").strip()
    if master and key == master:
        raise MissingKey(
            "LITELLM_EVAL_KEY equals LITELLM_MASTER_KEY. Eval and prod traffic "
            "share the org-level rate limit; without the split the harness DoSes "
            "the router. Generate a different virtual key."
        )
    return key


def master_key(*, environ: dict[str, str] | None = None) -> str:
    return require(
        "LITELLM_MASTER_KEY",
        why="LiteLLM's POST /model/new and /key/generate require the master key.",
        environ=environ,
    )
