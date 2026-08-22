"""Send the frozen probe set. Door 4: T0 before those endpoints serve traffic.

probe_set.record() exists; nothing had ever SENT a probe. This runner does.
Default is_t0=true. --limit is required so this is not 658 * 30 * 10 calls.

Dry-run returns the planned (endpoint, prompt, sample) grid without a network
call. The scheduler invokes this instead of only warning.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from switchboard import db
from switchboard.harness.transport_call import complete
from switchboard.keys import MissingKey, eval_key
from switchboard.probes import probe_set

log = logging.getLogger("switchboard.probes.runner")


class ProbeRefused(RuntimeError):
    pass


def _text(response: dict) -> str:
    choices = response.get("choices") or []
    if choices:
        return (choices[0].get("message") or {}).get("content") or ""
    blocks = response.get("content") or []
    return "".join(b.get("text", "") for b in blocks if isinstance(b, dict))


def _format_ok(kind: str, text: str, expect: dict | None) -> bool | None:
    if not expect:
        return None
    body = (text or "").strip()
    if expect.get("exact") is not None:
        return body.lower() == str(expect["exact"]).lower()
    if expect.get("contains"):
        return str(expect["contains"]).lower() in body.lower()
    if expect.get("word_count") is not None:
        return len(body.split()) == int(expect["word_count"])
    if expect.get("json_equals") is not None:
        try:
            return json.loads(body) == expect["json_equals"]
        except ValueError:
            return False
    if expect.get("markdown_table"):
        return "|" in body and "-" in body
    return None


def _refused(text: str) -> bool:
    low = (text or "").lstrip().lower()
    return low.startswith(("i'm sorry", "i am sorry", "i can't", "i cannot", "i won't"))


def load_prompts(probe_set_id: int) -> list[dict]:
    return db.fetchall(
        """SELECT id, idx, prompt, kind, expect
           FROM probe_prompt WHERE probe_set_id = %s ORDER BY idx""",
        (probe_set_id,),
    )


def plan_t0(*, endpoint_ids: list[int], prompts: list[dict],
            samples_per_prompt: int) -> list[dict]:
    """Pure grid. No I/O."""
    planned = []
    for eid in endpoint_ids:
        for p in prompts:
            for sample_idx in range(samples_per_prompt):
                planned.append({
                    "endpoint_id": eid,
                    "probe_prompt_id": p.get("id"),
                    "sample_idx": sample_idx,
                    "kind": p.get("kind"),
                })
    return planned


def run_t0(*, limit: int | None = 2, samples_per_prompt: int | None = None,
           is_t0: bool = True, dry_run: bool = False,
           version: str = "v1") -> dict[str, Any]:
    if limit is None or limit < 1:
        raise ProbeRefused(
            "T0 runner requires --limit (try --limit 2). "
            "Refusing 658 x prompts x 10."
        )

    boot = probe_set.bootstrap(version)
    missing = probe_set.endpoints_missing_t0()
    targets = missing[:limit]
    if not targets:
        return {"sent": 0, "missing_before": 0, "note": "every enabled endpoint has T0"}

    prompts = load_prompts(boot["probe_set_id"])
    if not prompts:
        raise ProbeRefused("probe set has no prompts; bootstrap() should have seeded them")

    n_samples = samples_per_prompt
    if n_samples is None:
        row = db.fetchone(
            "SELECT samples_per_prompt FROM probe_set WHERE id = %s",
            (boot["probe_set_id"],),
        )
        n_samples = int(row["samples_per_prompt"]) if row else 10
    # First-slice default: one sample unless the caller asked for more.
    # 10 samples * 18 prompts * even 2 endpoints is 360 calls.
    if samples_per_prompt is None and limit <= 4:
        n_samples = 1

    planned = plan_t0(
        endpoint_ids=[t["id"] for t in targets],
        prompts=prompts,
        samples_per_prompt=n_samples,
    )
    if dry_run:
        return {
            "dry_run": True,
            "probe_set_id": boot["probe_set_id"],
            "endpoints": len(targets),
            "prompts": len(prompts),
            "samples_per_prompt": n_samples,
            "planned": len(planned),
            "is_t0": is_t0,
        }

    try:
        eval_key()
    except MissingKey as exc:
        raise ProbeRefused(str(exc)) from exc

    eps = {r["id"]: r for r in db.fetchall(
        """SELECT e.id, e.provider_model_id, e.api_path, e.cot::text AS cot,
                  p.slug AS provider
           FROM endpoint e JOIN provider p ON p.id = e.provider_id
           WHERE e.id = ANY(%s)""",
        ([t["id"] for t in targets],),
    )}
    run_id = probe_set.new_run_id()
    db.execute(
        "INSERT INTO run (id, kind, planned_attempts, notes) VALUES (%s,'probe',%s,%s)",
        (run_id, len(planned), json.dumps({"is_t0": is_t0, "limit": limit})),
    )

    sent = 0
    errors = 0
    for item in planned:
        ep = eps[item["endpoint_id"]]
        prompt_row = next(p for p in prompts if p["id"] == item["probe_prompt_id"])
        messages = (prompt_row["prompt"] or {}).get("messages") or []
        t0 = time.perf_counter()
        row = complete(model=ep["provider_model_id"], messages=messages, max_tokens=128)
        text = _text(row.get("response") or {})
        usage = (row.get("response") or {}).get("usage") or {}
        expect = prompt_row.get("expect")
        if isinstance(expect, str):
            expect = json.loads(expect)
        try:
            probe_set.record(
                run_id=run_id,
                endpoint_id=item["endpoint_id"],
                probe_prompt_id=item["probe_prompt_id"],
                sample_idx=item["sample_idx"],
                is_t0=is_t0,
                access_path="litellm",
                tok_out=usage.get("completion_tokens") or usage.get("output_tokens"),
                tok_reasoning=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                if isinstance(usage.get("completion_tokens_details"), dict) else usage.get("reasoning_tokens"),
                latency_ms=row.get("latency_ms") or int((time.perf_counter() - t0) * 1000),
                stop_reason=((row.get("response") or {}).get("choices") or [{}])[0].get("finish_reason")
                if (row.get("response") or {}).get("choices") else (row.get("response") or {}).get("stop_reason"),
                refused=_refused(text) if text else None,
                format_ok=_format_ok(prompt_row.get("kind") or "", text, expect),
                text_out=text or None,
                cot_tier_seen=ep.get("cot"),
            )
            sent += 1
        except Exception:  # noqa: BLE001
            log.exception("failed to record probe")
            errors += 1

    db.execute(
        "UPDATE run SET finished_at = now(), completed_attempts = %s WHERE id = %s",
        (sent, run_id),
    )
    return {
        "dry_run": False,
        "run_id": run_id,
        "sent": sent,
        "errors": errors,
        "planned": len(planned),
        "is_t0": is_t0,
        "missing_after": len(probe_set.endpoints_missing_t0()),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json as _json
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="switchboard.probes.runner")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--samples", type=int, default=None,
                    help="samples per prompt; default 1 when --limit <= 4")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--not-t0", action="store_true", help="later-window probe, not the origin")
    args = ap.parse_args(argv)
    try:
        out = run_t0(limit=args.limit, samples_per_prompt=args.samples,
                     is_t0=not args.not_t0, dry_run=args.dry_run)
    except ProbeRefused as exc:
        log.error("%s", exc)
        return 2
    print(_json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
