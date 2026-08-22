"""The dispatch path: seeded cases -> transport -> write_samples.

A harness that appears to run and writes nothing is worse than one that raises.
This module refuses:

  * no eval key
  * no test_case rows (writer would skip every sample)
  * a run larger than the first slice without --allow-full

The first intended invocation is `--kind smoke --limit 2 --k 3`. That uses the
seeded handful, not the SUITE's 200-item theoretical grid. plan_sweep still
prints the full-grid bill; dispatch iterates real cases.
"""

from __future__ import annotations

import hashlib
import json
import logging
from decimal import Decimal
from typing import Any

from switchboard import db
from switchboard.config import settings
from switchboard.harness.local_grade import grade_case
from switchboard.harness.seed_cases import load_cases, seed as seed_cases
from switchboard.harness.transport_call import complete
from switchboard.harness.writer import Provenance, finish_run, write_samples
from switchboard.keys import eval_key
from switchboard.pricing import Price

log = logging.getLogger("switchboard.harness.dispatch")

# Verifiable tasks we actually seeded. The rest of SUITE has no join key yet.
FIRST_SLICE_TASKS = ("code_gen", "sql", "structured_extract", "classify_route")

# Until a first slice has written attempts, refuse anything that looks like a sweep.
FIRST_SLICE_MAX_ENDPOINTS = 4
FIRST_SLICE_MAX_CALLS = 60


class DispatchRefused(RuntimeError):
    pass


def _prompt_template_sha(cases: list[dict]) -> str:
    blob = json.dumps(
        [(c["id"], c.get("prompt_sha")) for c in cases],
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def load_endpoints(endpoint_ids: list[int]) -> list[dict]:
    if not endpoint_ids:
        return []
    return db.fetchall(
        """
        SELECT e.id, e.provider_model_id, e.api_path, e.lane::text AS lane,
               e.cot::text AS cot, m.slug, m.open_weights,
               p.slug AS provider, pr.id AS price_id,
               pr.usd_in, pr.usd_out, pr.usd_cache_read, pr.usd_cache_write,
               pr.usd_reasoning, pr.batch_discount, pr.overrides
        FROM endpoint e
        JOIN model m ON m.id = e.model_id
        JOIN provider p ON p.id = e.provider_id
        LEFT JOIN price pr ON pr.endpoint_id = e.id
          AND pr.effective_to IS NULL AND pr.confirmed
        WHERE e.id = ANY(%s)
        ORDER BY e.id
        """,
        (endpoint_ids,),
    )


def planned_calls(n_endpoints: int, n_cases: int, k: int) -> int:
    return n_endpoints * n_cases * k


def refuse_if_too_large(*, n_endpoints: int, n_cases: int, k: int,
                        allow_full: bool) -> None:
    calls = planned_calls(n_endpoints, n_cases, k)
    if allow_full:
        return
    if n_endpoints > FIRST_SLICE_MAX_ENDPOINTS or calls > FIRST_SLICE_MAX_CALLS:
        raise DispatchRefused(
            f"refusing {n_endpoints} endpoints x {n_cases} cases x k={k} "
            f"({calls} calls). First slice must stay small "
            f"(<={FIRST_SLICE_MAX_ENDPOINTS} endpoints, "
            f"<={FIRST_SLICE_MAX_CALLS} calls). Pass --limit 2 --k 3, "
            f"or --allow-full only after that path has written attempt rows. "
            f"A 60% run must not move the index."
        )


def _messages(case: dict) -> list[dict]:
    prompt = case.get("prompt") or {}
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return list(prompt.get("messages") or [{"role": "user", "content": ""}])


def _grade_into(row: dict, case: dict) -> None:
    if row.get("error") or (row.get("http_status") and int(row["http_status"]) >= 400):
        return
    grader = case.get("grader") or {}
    if isinstance(grader, str):
        grader = json.loads(grader)
    grade = grade_case(case["task_type_id"], grader, row.get("response") or {})
    if grade.grader_failed:
        row["error"] = grade.detail
        return
    row["score"] = grade.score
    if case["task_type_id"] == "structured_extract":
        row["expects_schema"] = True
        row["schema_valid"] = grade.passed if (grader.get("schema") and not grade.detail.startswith("not valid JSON")) else grade.passed


def run_endpoint_http(ep: dict, cases: list[dict], k_samples: int) -> list[dict]:
    """Smallest real path: k POSTs per case through the transport."""
    eval_key()  # fail loud before the first call
    rows: list[dict] = []
    for case in cases:
        messages = _messages(case)
        for sample_idx in range(k_samples):
            row = complete(model=ep["provider_model_id"], messages=messages)
            row["test_case_id"] = case["id"]
            row["sample_idx"] = sample_idx
            _grade_into(row, case)
            rows.append(row)
    return rows


def run_endpoint_inspect(ep: dict, cases: list[dict], k_samples: int) -> list[dict]:
    from switchboard.harness.inspect_bridge import run_inspect

    rows = run_inspect(cases, model_name=ep["provider_model_id"], k_samples=k_samples)
    by_id = {c["id"]: c for c in cases}
    for row in rows:
        case = by_id.get(row.get("test_case_id"))
        if case:
            _grade_into(row, case)
    return rows


def dispatch(sweep, run_id: str, *, allow_full: bool = False,
             use_inspect: bool | None = None) -> dict[str, Any]:
    """Write attempt rows for the endpoints in `sweep`. Raises rather than no-op."""
    eval_key()
    endpoint_ids = []
    seen: set[int] = set()
    for p in sweep.plans:
        if p.endpoint_id not in seen:
            seen.add(p.endpoint_id)
            endpoint_ids.append(p.endpoint_id)

    if not endpoint_ids:
        raise DispatchRefused("sweep has no endpoints; catalog is empty or --limit 0")

    seeded = seed_cases()
    cases = load_cases(FIRST_SLICE_TASKS)
    if not cases:
        raise DispatchRefused(
            "no frozen test_case rows after seed. "
            "Run: python -m switchboard.harness.seed_cases"
        )

    refuse_if_too_large(
        n_endpoints=len(endpoint_ids), n_cases=len(cases),
        k=sweep.k_samples, allow_full=allow_full,
    )

    endpoints = load_endpoints(endpoint_ids)
    if not endpoints:
        raise DispatchRefused("endpoint ids from the plan are not in the catalog")

    if use_inspect is None:
        from switchboard.harness.inspect_bridge import inspect_available
        use_inspect = inspect_available()

    written = 0
    usd = Decimal(0)
    sha = _prompt_template_sha(cases)
    stats_by_ep: list[dict] = []

    for ep in endpoints:
        if use_inspect:
            try:
                rows = run_endpoint_inspect(ep, cases, sweep.k_samples)
            except Exception as exc:  # noqa: BLE001 -- fall back to the HTTP path
                log.warning("inspect_ai path failed (%s); using HTTP transport", exc)
                rows = run_endpoint_http(ep, cases, sweep.k_samples)
        else:
            rows = run_endpoint_http(ep, cases, sweep.k_samples)

        price = Price.from_row(ep) if ep.get("usd_in") is not None else None
        store_reasoning = bool(ep.get("open_weights")) and settings.cot_retention_raw == "raw"
        prov = Provenance(
            access_path="litellm",
            provider_model_id=ep["provider_model_id"],
            api_path=ep["api_path"],
            lane=ep["lane"] or "normalized",
            prompt_template_sha=sha,
            price_id=ep.get("price_id"),
            cot_tier=ep.get("cot"),
        )
        st = write_samples(
            rows, run_id=run_id, endpoint_id=ep["id"],
            provenance=prov, price=price, store_reasoning=store_reasoning,
        )
        written += st.written
        stats_by_ep.append({"endpoint_id": ep["id"], "written": st.written,
                            "skipped_no_case": st.skipped_no_case,
                            "by_outcome": st.by_outcome})

    planned = planned_calls(len(endpoints), len(cases), sweep.k_samples)
    finish_run(run_id, planned=planned, completed=written, usd_actual=usd)
    return {
        "run_id": run_id,
        "seed": seeded,
        "endpoints": len(endpoints),
        "cases": len(cases),
        "k": sweep.k_samples,
        "planned": planned,
        "written": written,
        "inspect_ai": bool(use_inspect),
        "per_endpoint": stats_by_ep,
    }
