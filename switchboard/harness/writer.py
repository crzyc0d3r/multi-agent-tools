"""samples_df() -> attempt. The join between inspect_ai and the schema.

This is the reason Decision #1 picked inspect_ai: it is the only candidate with a
documented row-per-attempt dataframe carrying a join key straight into SQL. That
join is the whole content of P1 -- everything downstream reads `attempt`, and
anything lost here cannot be recovered without re-running and re-paying for the
sweep (Door 2).

Two things this module refuses to do:

  * infer an outcome from a score. A missing score is not a zero; a 429 is not a
    wrong answer. Attribution comes from `outcome.py` and is carried through.
  * write a row without provenance. Access path, provider model id, thinking
    config, sampling params and the prompt-template hash go on every row, because
    the same model id reached two ways is empirically two different things.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Iterable, Sequence

from switchboard import db
from switchboard.harness.outcome import Attribution, classify_http, classify_success
from switchboard.pricing import Price, cost_fn

INSERT = """
INSERT INTO attempt
  (started_at, run_id, endpoint_id, test_case_id, sample_idx, outcome, score,
   latency_ms, ttft_ms, tok_in, tok_out, tok_cached_in, tok_reasoning, usd_cost,
   response, access_path, provider_model_id, api_path, lane, thinking_config,
   sampling_params, stripped_params, prompt_template_sha, price_id,
   response_fingerprint, stop_reason, cot_tier_seen, reasoning_text, error_class)
VALUES
  (%(started_at)s, %(run_id)s, %(endpoint_id)s, %(test_case_id)s, %(sample_idx)s,
   %(outcome)s, %(score)s, %(latency_ms)s, %(ttft_ms)s, %(tok_in)s, %(tok_out)s,
   %(tok_cached_in)s, %(tok_reasoning)s, %(usd_cost)s, %(response)s,
   %(access_path)s, %(provider_model_id)s, %(api_path)s, %(lane)s,
   %(thinking_config)s, %(sampling_params)s, %(stripped_params)s,
   %(prompt_template_sha)s, %(price_id)s, %(response_fingerprint)s,
   %(stop_reason)s, %(cot_tier_seen)s, %(reasoning_text)s, %(error_class)s)
"""


@dataclass(frozen=True)
class Provenance:
    """The columns that are cheap now and unrecoverable later.

    OpenRouter forces display=summarized for Anthropic while direct calls default
    to omitted, so identical model ids across access paths return different
    content under different terms. Without these, routing drift and model drift
    are indistinguishable after the fact.
    """

    access_path: str
    provider_model_id: str
    api_path: str
    lane: str
    prompt_template_sha: str
    thinking_config: dict | None = None
    sampling_params: dict | None = None
    stripped_params: Sequence[str] = ()
    price_id: int | None = None
    cot_tier: str | None = None


@dataclass
class WriteStats:
    written: int = 0
    by_outcome: dict[str, int] = field(default_factory=dict)
    skipped_no_case: int = 0

    def bump(self, outcome: str) -> None:
        self.written += 1
        self.by_outcome[outcome] = self.by_outcome.get(outcome, 0) + 1

    @property
    def scored(self) -> int:
        return self.by_outcome.get("scored", 0)


def attribute_row(row: dict) -> Attribution:
    """Decide the outcome for one inspect_ai sample.

    inspect_ai reports an error string for transport failures and a score for
    completed ones. The order matters: a row that errored has no meaningful
    score, and reading its score first would record an infrastructure failure as
    a wrong answer.
    """
    status = row.get("http_status")
    if row.get("error") or (status and int(status) >= 400):
        if status:
            return classify_http(int(status), row.get("error_body") or {}, row.get("headers"))
        # No status at all means it never reached a provider -- ours, not theirs.
        return Attribution("harness_error", None, True, False, False, str(row["error"]))

    return classify_success(
        row.get("response") or {},
        expects_schema=bool(row.get("expects_schema")),
        schema_valid=row.get("schema_valid"),
    )


def fingerprint(response: dict) -> str | None:
    """Lets a score shift be attributed to a MODEL CHANGE rather than to noise.

    Providers ship silent updates behind stable aliases, so the response shape
    itself -- system fingerprint where offered, else a hash of the structural
    envelope -- is the only local evidence that the thing on the other end
    changed.
    """
    if not response:
        return None
    fp = response.get("system_fingerprint")
    if fp:
        return str(fp)
    shape = {
        "keys": sorted(response.keys()),
        "model": response.get("model"),
        "choice_keys": sorted((response.get("choices") or [{}])[0].keys())
        if response.get("choices") else [],
    }
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()[:32]


def _usage(response: dict) -> dict[str, int]:
    """Usage, from either wire format.

    Without stream_options.include_usage verified end to end a streamed request
    is uncostable and silently absent from the index -- so a missing usage block
    is surfaced as zeros the caller can detect, never silently imputed.
    """
    u = response.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    out_details = u.get("completion_tokens_details") or {}
    return {
        "tok_in": u.get("prompt_tokens") or u.get("input_tokens") or 0,
        "tok_out": u.get("completion_tokens") or u.get("output_tokens") or 0,
        "tok_cached_in": (details.get("cached_tokens")
                          or u.get("cache_read_input_tokens") or 0),
        "tok_reasoning": (out_details.get("reasoning_tokens")
                          or u.get("reasoning_tokens") or 0),
    }


def write_samples(
    rows: Iterable[dict],
    *,
    run_id: str,
    endpoint_id: int,
    provenance: Provenance,
    price: Price | None = None,
    store_reasoning: bool = False,
) -> WriteStats:
    """Write one endpoint's samples_df rows into `attempt`.

    `store_reasoning` is Door 5, decided per tier by the caller: raw traces on
    open weights are cheap and unencumbered; summaries are the expensive,
    weakly-informative middle; opaque blobs are never stored here at all.
    """
    stats = WriteStats()

    for row in rows:
        if not row.get("test_case_id"):
            # A sample with no join key cannot be attributed to an item, and an
            # unattributable row would corrupt the per-item bootstrap.
            stats.skipped_no_case += 1
            continue

        attribution = attribute_row(row)
        response = row.get("response") or {}
        usage = _usage(response)

        usd = None
        if price is not None and attribution.counted_at_all:
            usd = cost_fn(
                price,
                prompt_tokens=usage["tok_in"],
                output_tokens=usage["tok_out"],
                cached_input_tokens=min(usage["tok_cached_in"], usage["tok_in"]),
                reasoning_tokens=usage["tok_reasoning"],
                at=row.get("started_at") or datetime.now(timezone.utc),
                batch=bool(row.get("batch")),
            ).usd_total

        db.execute(INSERT, {
            "started_at": row.get("started_at") or datetime.now(timezone.utc),
            "run_id": run_id,
            "endpoint_id": endpoint_id,
            "test_case_id": row["test_case_id"],
            "sample_idx": row.get("sample_idx", 0),
            "outcome": attribution.outcome,
            # NULL unless actually scored. A missing score is not a zero.
            "score": row.get("score") if attribution.outcome == "scored" else None,
            "latency_ms": row.get("latency_ms"),
            "ttft_ms": row.get("ttft_ms"),
            **usage,
            "usd_cost": usd,
            # Door 2: the full response, so a re-grade never means re-spending.
            "response": json.dumps(response) if response else None,
            "access_path": provenance.access_path,
            "provider_model_id": provenance.provider_model_id,
            "api_path": provenance.api_path,
            "lane": provenance.lane,
            "thinking_config": (json.dumps(provenance.thinking_config)
                                if provenance.thinking_config else None),
            "sampling_params": (json.dumps(provenance.sampling_params)
                                if provenance.sampling_params else None),
            "stripped_params": list(provenance.stripped_params),
            "prompt_template_sha": provenance.prompt_template_sha,
            "price_id": provenance.price_id,
            "response_fingerprint": fingerprint(response),
            "stop_reason": _stop_reason(response),
            "cot_tier_seen": provenance.cot_tier,
            "reasoning_text": row.get("reasoning_text") if store_reasoning else None,
            "error_class": attribution.error_class.value if attribution.error_class else None,
        })
        stats.bump(attribution.outcome)

    return stats


def _stop_reason(response: dict) -> str | None:
    if not response:
        return None
    choices = response.get("choices") or []
    if choices:
        return choices[0].get("finish_reason")
    return response.get("stop_reason")


def finish_run(run_id: str, *, planned: int, completed: int, usd_actual: Decimal | None,
               threshold: float = 0.95) -> bool:
    """Close a run and record whether it met quorum.

    A run that did not meet quorum still keeps every attempt it produced -- the
    evidence is real. What it must not do is move the index, because a fit built
    from a partial sweep reflects whichever providers happened to be up.
    """
    from switchboard.harness.preflight import quorum_met

    met = quorum_met(completed, planned, threshold)
    db.execute(
        """UPDATE run SET finished_at = now(), planned_attempts = %s,
                          completed_attempts = %s, quorum_met = %s, usd_actual = %s
           WHERE id = %s""",
        (planned, completed, met, usd_actual, run_id),
    )
    return met
