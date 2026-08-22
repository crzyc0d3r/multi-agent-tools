"""Surface-deprecation probes. Schema: compat_probe + provider.live_surfaces.

xAI retiring /v1/chat/completions in favour of /v1/responses will not announce
itself as a parameter error. This module hits advertised surfaces, writes
compat_probe (006_probes.sql), and refreshes provider.live_surfaces (002 --
the column lives on provider, not endpoint; README said endpoint by mistake).

An unauthenticated probe is enough for the retirement catch: 401/405 means the
path still exists, 404/410 means it is gone. A completion is not sent, so this
is not a sweep and does not need provider keys. Keys, when present, are used
only as Authorization so a 401 is not confused with a missing route.

Callable from discovery and from the scheduler. Always take --limit.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable
from urllib.parse import urljoin

import httpx

from switchboard import db

log = logging.getLogger("switchboard.probes.compat")

# Documented public API roots. Unknown providers are skipped, not guessed.
PROVIDER_BASE = {
    "openrouter": "https://openrouter.ai/api",
    "vercel": "https://ai-gateway.vercel.sh",
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com",
    "xai": "https://api.x.ai",
    "groq": "https://api.groq.com/openai",
    "deepseek": "https://api.deepseek.com",
}

# Extra surfaces the retirement catch cares about, on top of endpoint.api_path.
PROVIDER_EXTRA_SURFACES = {
    "xai": ("/v1/chat/completions", "/v1/responses"),
    "openai": ("/v1/chat/completions", "/v1/responses"),
    "anthropic": ("/v1/messages", "/v1/chat/completions"),
}

# HTTP statuses that mean "this path is still served".
LIVE_STATUS = frozenset({200, 201, 204, 400, 401, 403, 405, 422, 429})
GONE_STATUS = frozenset({404, 410})

TIMEOUT = httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0)

INSERT = """
INSERT INTO compat_probe (endpoint_id, check_name, passed, http_status, detail)
VALUES (%(endpoint_id)s, %(check_name)s, %(passed)s, %(http_status)s, %(detail)s)
"""


def advertised_surfaces(provider: str, api_path: str) -> list[str]:
    """Deduped list: the catalog path plus known alternates for that provider."""
    extra = PROVIDER_EXTRA_SURFACES.get(provider, ())
    out: list[str] = []
    for path in (api_path, *extra):
        if path and path not in out:
            out.append(path)
    return out


def interpret_status(status: int | None) -> bool:
    """True if the surface still answers. None (network) is a failed probe."""
    if status is None:
        return False
    if status in GONE_STATUS:
        return False
    if status in LIVE_STATUS:
        return True
    # 5xx: the surface exists; the provider is sick. Count as live so a
    # transient outage is not recorded as a retirement.
    return status >= 500


def probe_url(base: str, path: str) -> str:
    return urljoin(base.rstrip("/") + "/", path.lstrip("/"))


def hit_surface(url: str, *, headers: dict[str, str] | None = None,
                client: httpx.Client | None = None) -> dict[str, Any]:
    """POST a tiny invalid body. We want the status, not a completion."""
    own = client is None
    c = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    try:
        r = c.post(url, json={"model": "switchboard-compat-probe", "messages": []},
                   headers=headers or {})
        return {"http_status": r.status_code, "passed": interpret_status(r.status_code),
                "detail": {"url": url}}
    except httpx.TransportError as exc:
        return {"http_status": None, "passed": False,
                "detail": {"url": url, "error": str(exc)}}
    finally:
        if own:
            c.close()


def auth_headers(provider: str, environ: dict[str, str] | None = None) -> dict[str, str]:
    from switchboard.keys import present, provider_key_env
    import os

    env = environ if environ is not None else os.environ
    name = provider_key_env(provider)
    if not name or not present(name, env):
        return {}
    key = env[name].strip()
    if provider == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    return {"authorization": f"Bearer {key}"}


def plan_probes(endpoints: Iterable[dict]) -> list[dict]:
    """Pure: what we would hit. No network."""
    planned = []
    for ep in endpoints:
        provider = ep["provider"]
        base = PROVIDER_BASE.get(provider)
        if not base:
            continue
        for path in advertised_surfaces(provider, ep.get("api_path") or ""):
            planned.append({
                "endpoint_id": ep["id"],
                "provider": provider,
                "check_name": path,
                "url": probe_url(base, path),
            })
    return planned


def write_probe(row: dict) -> None:
    db.execute(INSERT, {
        "endpoint_id": row["endpoint_id"],
        "check_name": row["check_name"],
        "passed": row["passed"],
        "http_status": row.get("http_status"),
        "detail": json.dumps(row.get("detail") or {}),
    })


def refresh_live_surfaces(provider_id: int, surfaces: list[str]) -> None:
    db.execute(
        "UPDATE provider SET live_surfaces = %s WHERE id = %s",
        (surfaces, provider_id),
    )


def live_surfaces_from_results(results: list[dict]) -> dict[str, list[str]]:
    """provider slug -> sorted unique surfaces that passed."""
    by: dict[str, set[str]] = {}
    for r in results:
        if r.get("passed"):
            by.setdefault(r["provider"], set()).add(r["check_name"])
    return {k: sorted(v) for k, v in by.items()}


def load_endpoints(ids: list[int] | None = None, *, limit: int | None = None) -> list[dict]:
    sql = """
    SELECT e.id, e.api_path, e.provider_id, p.slug AS provider
    FROM endpoint e
    JOIN provider p ON p.id = e.provider_id
    WHERE e.enabled
    """
    params: tuple = ()
    if ids:
        sql += " AND e.id = ANY(%s)"
        params = (ids,)
    sql += " ORDER BY e.id"
    if limit:
        sql += " LIMIT %s"
        params = params + (limit,) if params else (limit,)
    return db.fetchall(sql, params or None)


def run(*, endpoint_ids: list[int] | None = None, limit: int | None = 8,
        dry_run: bool = False) -> dict:
    """Probe advertised surfaces. Default limit keeps this off the 658 path."""
    if not dry_run and limit is None:
        raise RuntimeError(
            "compat probes require --limit (try --limit 8). Refusing an unbounded "
            "pass over the catalog."
        )
    endpoints = load_endpoints(endpoint_ids, limit=limit)
    planned = plan_probes(endpoints)
    if dry_run:
        return {"dry_run": True, "endpoints": len(endpoints), "planned": len(planned),
                "checks": [{"endpoint_id": p["endpoint_id"], "check_name": p["check_name"]}
                           for p in planned]}

    results = []
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as client:
        for item in planned:
            hit = hit_surface(item["url"], headers=auth_headers(item["provider"]),
                              client=client)
            row = {**item, **hit}
            write_probe(row)
            results.append(row)

    by_provider = live_surfaces_from_results(results)
    # Refresh every provider we touched, including those with zero live surfaces.
    touched = {ep["provider"]: ep["provider_id"] for ep in endpoints}
    for slug, pid in touched.items():
        refresh_live_surfaces(pid, by_provider.get(slug, []))

    return {
        "dry_run": False,
        "endpoints": len(endpoints),
        "probes": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "live_surfaces": by_provider,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json as _json
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="switchboard.probes.compat")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    print(_json.dumps(run(limit=args.limit, dry_run=args.dry_run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
