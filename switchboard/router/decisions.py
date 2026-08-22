"""Writing the counterfactual log. Door 1.

"Log the full candidate set, each candidate's index score AT THAT MOMENT, the
immutable fit_id, which filter eliminated each rejected candidate, and the
selection propensity of the action taken -- from the very first request."

None of it can be backfilled. Without it, every future routing-policy change
requires a fresh live A/B costing real money and weeks of traffic; with it, a new
policy is evaluated off the existing log for free.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone

from switchboard import db
from switchboard.config import settings
from switchboard.router.types import Decision

INSERT_DECISION = """
INSERT INTO route_decision
  (at, session_id, request_id, fit_id, policy_version, auto_mode,
   task_type_id, classifier_conf, difficulty, eliminated, candidates,
   chosen_endpoint_id, propensity, reason, tie_broken_on, decide_ms,
   escalate_to_endpoint_id)
VALUES (%(at)s, %(session_id)s, %(request_id)s, %(fit_id)s, %(policy_version)s,
        %(auto_mode)s, %(task_type_id)s, %(classifier_conf)s, %(difficulty)s,
        %(eliminated)s, %(candidates)s, %(chosen)s, %(propensity)s, %(reason)s,
        %(tie_broken_on)s, %(decide_ms)s, %(escalate_to)s)
RETURNING id, at
"""


def _candidates_json(d: Decision) -> str:
    """The scores AS THEY WERE at decision time -- not a pointer to a table that
    will be rebuilt by the next fit. A candidate list that has to be re-derived
    later is not a counterfactual record, it is a guess about one."""
    return json.dumps([
        {
            "endpoint_id": s.endpoint.id,
            "model": s.endpoint.model_slug,
            "provider": s.endpoint.provider,
            "utility": round(s.utility, 6),
            "usd": str(s.usd),
            "priced": s.priced,
            "p95_latency_ms": s.p95_latency_ms,
            "source": s.source,
            "quality": None if s.cell is None else float(s.cell.quality),
            "quality_lo": None if s.cell is None else float(s.cell.quality_lo),
            "quality_hi": None if s.cell is None else float(s.cell.quality_hi),
            "n_scored": None if s.cell is None else s.cell.n_scored,
        }
        for s in d.candidates
    ])


def _eliminated_json(d: Decision) -> str:
    return json.dumps([
        {"endpoint_id": e.id, "model": e.model_slug, "filter": why}
        for e, why in d.eliminated
    ])


def write_decision(d: Decision, *, request_id: str, session_id: str) -> tuple[int, datetime]:
    row = db.fetchone(INSERT_DECISION, {
        "at": datetime.now(timezone.utc),
        "session_id": session_id,
        "request_id": request_id,
        "fit_id": d.fit_id,
        "policy_version": d.policy_version or "v1",
        "auto_mode": d.auto_mode,
        "task_type_id": d.task_type_id,
        "classifier_conf": d.classifier_conf,
        "difficulty": d.difficulty,
        "eliminated": _eliminated_json(d),
        "candidates": _candidates_json(d),
        "chosen": d.endpoint.id,
        "propensity": d.propensity,
        "reason": d.reason,
        "tie_broken_on": d.tie_broken_on,
        "decide_ms": d.decide_ms,
        "escalate_to": d.escalate_to.id if d.escalate_to else None,
    })
    return row["id"], row["at"]


INSERT_OUTCOME = """
INSERT INTO prod_outcome
  (at, decision_id, decision_at, endpoint_id, schema_ok, tool_ok, retried,
   latency_ms, ttft_ms, tok_in, tok_out, tok_cached_in, tok_reasoning,
   usd_cost, outcome, error_class, prompt_sha)
VALUES (%(at)s, %(decision_id)s, %(decision_at)s, %(endpoint_id)s, %(schema_ok)s,
        %(tool_ok)s, %(retried)s, %(latency_ms)s, %(ttft_ms)s, %(tok_in)s,
        %(tok_out)s, %(tok_cached_in)s, %(tok_reasoning)s, %(usd_cost)s,
        %(outcome)s, %(error_class)s, %(prompt_sha)s)
"""


def prompt_sha(messages: list[dict]) -> str:
    """Door 6 middle path: a hash ALWAYS, the text only on harvest.

    This is what keeps the flywheel alive without turning Postgres into a
    prompt/response lake that is immediately in scope for retention policy,
    encryption, DSARs and breach exposure.
    """
    payload = json.dumps(messages, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_outcome(**kw) -> None:
    kw.setdefault("at", datetime.now(timezone.utc))
    for k in ("schema_ok", "tool_ok", "retried", "ttft_ms", "tok_cached_in",
              "tok_reasoning", "error_class"):
        kw.setdefault(k, None)
    db.execute(INSERT_OUTCOME, kw)


HARVEST = """
INSERT INTO harvest_queue (prompt_sha, prompt, reason, task_type_id)
VALUES (%s, %s, %s, %s)
ON CONFLICT (prompt_sha) DO NOTHING
"""


def harvest(messages: list[dict], reason: str, task_type_id: str | None) -> None:
    """Promote a request into the rolling split -- the flywheel, and the only eval
    set on earth provably not in anyone's training data.

    This is the ONE place production prompt text is persisted, and entering it is
    a deliberate act with a reason attached rather than a side effect of logging.
    """
    db.execute(HARVEST, (prompt_sha(messages), json.dumps(messages), reason, task_type_id))


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:24]}"


def session_uuid(raw: str | None) -> str:
    """A caller-supplied session id must not become a way to write arbitrary
    values into a uuid column; hash anything that is not already one."""
    if raw:
        try:
            return str(uuid.UUID(raw))
        except ValueError:
            return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))
    return str(uuid.uuid4())
