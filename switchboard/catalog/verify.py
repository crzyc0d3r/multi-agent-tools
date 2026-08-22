"""Parser verification harness. Live fetch only when keys exist.

parse_anthropic / parse_openai were written against documented shapes. This
module:

  * always parses committed fixtures (including Anthropic's documented
    max_input_tokens: 0 placeholder)
  * if ANTHROPIC_API_KEY / OPENAI_API_KEY are set, fetches live JSON, writes a
    snapshot under artifacts/catalog_snapshots/ (gitignored), and runs the same
    parsers
  * never prints secrets

It does not mark the parsers verified. That takes a captured live payload.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from switchboard.catalog.sources import RawCatalog, parse_anthropic, parse_openai
from switchboard.keys import present

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "catalog"
SNAPSHOT_DIR = ROOT / "artifacts" / "catalog_snapshots"


def load_raw(path: Path, source: str) -> RawCatalog:
    from datetime import datetime, timezone

    payload = json.loads(path.read_text(encoding="utf-8"))
    return RawCatalog(source, 200, payload, datetime.now(timezone.utc))


def check_anthropic(raw: RawCatalog) -> dict[str, Any]:
    rows = parse_anthropic(raw)
    zeros = []
    for m in raw.payload.get("data", []):
        if (m.get("max_input_tokens") or 0) == 0:
            zeros.append(m.get("id"))
    parsed_ctx = {p.provider_model_id: p.ctx_in for p in rows}
    fallback_used = [mid for mid in zeros if mid in parsed_ctx and parsed_ctx[mid] > 0]
    return {
        "source": "anthropic",
        "rows": len(rows),
        "documented_zero_ids": zeros,
        "fallback_ctx_used": fallback_used,
        "sample_ctx": {p.provider_model_id: p.ctx_in for p in rows[:5]},
    }


def check_openai(raw: RawCatalog) -> dict[str, Any]:
    rows = parse_openai(raw)
    raw_ids = [m.get("id") for m in raw.payload.get("data", [])]
    kept = [p.provider_model_id for p in rows]
    return {
        "source": "openai",
        "raw_ids": len(raw_ids),
        "kept": len(kept),
        "dropped_non_gpt": [i for i in raw_ids if i and not str(i).startswith(("gpt", "o", "chatgpt"))],
    }


def fixtures_report() -> dict[str, Any]:
    anthro = FIXTURES / "anthropic_documented.json"
    openai = FIXTURES / "openai_documented.json"
    out: dict[str, Any] = {}
    if anthro.is_file():
        out["anthropic_fixture"] = check_anthropic(load_raw(anthro, "anthropic"))
    if openai.is_file():
        out["openai_fixture"] = check_openai(load_raw(openai, "openai"))
    return out


def snapshot_live() -> dict[str, Any]:
    """Fetch only when the matching key exists. Writes artifacts/, no stdout secrets."""
    from datetime import datetime, timezone

    from switchboard.catalog.sources import fetch

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"fetched": [], "skipped": []}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if present("ANTHROPIC_API_KEY"):
        import os

        raw = fetch("anthropic", headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
        })
        dest = SNAPSHOT_DIR / f"anthropic_{stamp}.json"
        dest.write_text(json.dumps(raw.payload, indent=2), encoding="utf-8")
        out["fetched"].append({"source": "anthropic", "status": raw.http_status,
                               "path": str(dest), **check_anthropic(raw)})
    else:
        out["skipped"].append("anthropic: ANTHROPIC_API_KEY empty")

    if present("OPENAI_API_KEY"):
        import os

        raw = fetch("openai", headers={
            "authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        })
        dest = SNAPSHOT_DIR / f"openai_{stamp}.json"
        dest.write_text(json.dumps(raw.payload, indent=2), encoding="utf-8")
        out["fetched"].append({"source": "openai", "status": raw.http_status,
                               "path": str(dest), **check_openai(raw)})
    else:
        out["skipped"].append("openai: OPENAI_API_KEY empty")

    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="switchboard.catalog.verify")
    ap.add_argument("--live", action="store_true",
                    help="fetch Anthropic/OpenAI only if those keys are set")
    args = ap.parse_args(argv)
    report = {"fixtures": fixtures_report()}
    if args.live:
        report["live"] = snapshot_live()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
