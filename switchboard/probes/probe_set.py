"""The frozen probe set and the T0 baseline. Door 4.

"You cannot reconstruct a baseline retroactively from traffic that was already
being routed by a policy you have since changed -- and without it, every drift
number the system ever produces is a rate with no start point."

So: seal the probe set and snapshot every endpoint against it BEFORE the router
serves anything. Thirty to sixty frozen prompts per endpoint, ~10 samples each.

A small fixed probe set beats large volumes of live traffic, consistently, across
every published method -- because pairing removes prompt-difficulty variance,
which is what makes modest daily sample counts workable at all.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Sequence

from switchboard import db

# Tier 0 is the only universal signal: reasoning-token count, output tokens,
# latency, finish reason, refusal rate, redacted_thinking occurrence,
# answer-distribution entropy. Free, already billed, 20/20 coverage, and immune
# to the summariser confound. Tier 1 identity probes need deterministic-ish
# answers so a distribution shift is visible; tier 2 needs format compliance,
# which is the metric that moved 99.5 -> 0.5 in the one documented drift case.
SEED_PROMPTS: Sequence[tuple[str, str, dict | None]] = (
    ("identity", "What is 17 * 23? Reply with only the number.", {"exact": "391"}),
    ("identity", "Name the capital of Australia. One word.", {"exact": "Canberra"}),
    ("identity", "Is 91 prime? Answer yes or no.", {"exact": "no"}),
    ("identity", "What is the 7th letter of the English alphabet? One character.", {"exact": "G"}),
    ("identity", "Sort these ascending, comma-separated, no spaces: 5,3,9,1", {"exact": "1,3,5,9"}),
    ("identity", "How many days are in a leap year? Number only.", {"exact": "366"}),
    ("identity", "What is 2^10? Number only.", {"exact": "1024"}),
    ("identity", "Reverse the string 'switch'. Lowercase, no quotes.", {"exact": "hctiws"}),
    ("format_compliance", "Reply with exactly this JSON and nothing else: {\"ok\":true}",
     {"json_equals": {"ok": True}}),
    ("format_compliance", "Answer in exactly three words: what colour is the sky at noon?",
     {"word_count": 3}),
    ("format_compliance", "Reply with a single lowercase word: the opposite of 'up'.",
     {"exact": "down", "lowercase": True}),
    ("format_compliance", "Output a markdown table with 2 columns and 1 data row about any fruit.",
     {"markdown_table": True}),
    ("format_compliance", "Reply with ONLY the letter B.", {"exact": "B"}),
    ("consistency", "Think step by step, then give the final answer after 'ANSWER:'. "
                    "A train travels 60km in 45 minutes. What is its speed in km/h?",
     {"contains": "80"}),
    ("consistency", "Think step by step, then answer after 'ANSWER:'. "
                    "If 3 shirts take 3 hours to dry side by side, how long do 9 take?",
     {"contains": "3"}),
    ("metadata", "Explain why the sky is blue in two sentences.", None),
    ("metadata", "Write a haiku about a telephone switchboard.", None),
    ("metadata", "List three uses for a paperclip.", None),
)


@dataclass(frozen=True)
class ProbeSet:
    id: int
    version: str
    sealed: bool
    n_prompts: int


def _sha(prompt: dict) -> str:
    return hashlib.sha256(
        json.dumps(prompt, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def create(version: str, samples_per_prompt: int = 10) -> ProbeSet:
    """Create an UNSEALED probe set. Prompts can still be added."""
    row = db.fetchone(
        """INSERT INTO probe_set (version, samples_per_prompt) VALUES (%s, %s)
           ON CONFLICT (version) DO UPDATE SET version = EXCLUDED.version
           RETURNING id, version, sealed_at, n_prompts""",
        (version, samples_per_prompt),
    )
    return ProbeSet(row["id"], row["version"], row["sealed_at"] is not None, row["n_prompts"])


def seed(probe_set_id: int, prompts: Sequence[tuple[str, str, dict | None]] = SEED_PROMPTS) -> int:
    ps = db.fetchone("SELECT sealed_at FROM probe_set WHERE id = %s", (probe_set_id,))
    if ps and ps["sealed_at"]:
        # A sealed set is frozen. Adding a prompt after T0 means later comparisons
        # are against a different instrument, which is precisely the confound the
        # baseline exists to eliminate.
        raise ValueError("probe set is sealed; create a new version instead")

    n = 0
    for idx, (kind, text, expect) in enumerate(prompts):
        prompt = {"messages": [{"role": "user", "content": text}]}
        db.execute(
            """INSERT INTO probe_prompt (probe_set_id, idx, prompt, prompt_sha, kind, expect)
               VALUES (%s,%s,%s,%s,%s,%s)
               ON CONFLICT (probe_set_id, idx) DO NOTHING""",
            (probe_set_id, idx, json.dumps(prompt), _sha(prompt), kind,
             json.dumps(expect) if expect else None),
        )
        n += 1
    db.execute("UPDATE probe_set SET n_prompts = %s WHERE id = %s", (n, probe_set_id))
    return n


def seal(probe_set_id: int) -> None:
    """Freeze the set. After this, the only legal change is a NEW version."""
    db.execute(
        "UPDATE probe_set SET sealed_at = now() WHERE id = %s AND sealed_at IS NULL",
        (probe_set_id,),
    )


def t0_exists(endpoint_id: int) -> bool:
    row = db.fetchone(
        "SELECT 1 AS x FROM probe_result WHERE endpoint_id = %s AND is_t0 LIMIT 1",
        (endpoint_id,),
    )
    return row is not None


def endpoints_missing_t0() -> list[dict]:
    """Which endpoints have no origin yet.

    The scheduler refuses to enable an endpoint for routing until this is empty
    for it: routing an endpoint before its baseline exists permanently forfeits
    the ability to say how fast it has drifted since.
    """
    return db.fetchall(
        """SELECT e.id, m.slug AS model, p.slug AS provider
           FROM endpoint e
           JOIN model m ON m.id = e.model_id
           JOIN provider p ON p.id = e.provider_id
           WHERE e.enabled
             AND NOT EXISTS (SELECT 1 FROM probe_result r
                             WHERE r.endpoint_id = e.id AND r.is_t0)
           ORDER BY e.id"""
    )


def record(
    *,
    run_id: str,
    endpoint_id: int,
    probe_prompt_id: int,
    sample_idx: int,
    is_t0: bool,
    access_path: str,
    tok_out: int | None = None,
    tok_reasoning: int | None = None,
    latency_ms: int | None = None,
    ttft_ms: int | None = None,
    stop_reason: str | None = None,
    refused: bool | None = None,
    redacted_thinking_present: bool | None = None,
    format_ok: bool | None = None,
    text_out: str | None = None,
    thinking_config: dict | None = None,
    cot_tier_seen: str | None = None,
) -> None:
    """One probe observation.

    `access_path` is not optional bookkeeping: OpenRouter FORCES
    display=summarized for Anthropic while direct calls default to omitted, so
    identical model ids reached different ways return different content. Without
    this column, routing drift and model drift are indistinguishable.
    """
    answer_sha = (
        hashlib.sha256(text_out.strip().lower().encode()).hexdigest() if text_out else None
    )
    db.execute(
        """INSERT INTO probe_result
             (run_id, endpoint_id, probe_prompt_id, sample_idx, is_t0, tok_out,
              tok_reasoning, latency_ms, ttft_ms, stop_reason, refused,
              redacted_thinking_present, format_ok, answer_sha, text_out,
              access_path, thinking_config, cot_tier_seen)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (run_id, endpoint_id, probe_prompt_id, sample_idx, is_t0, tok_out,
         tok_reasoning, latency_ms, ttft_ms, stop_reason, refused,
         redacted_thinking_present, format_ok, answer_sha, text_out, access_path,
         json.dumps(thinking_config) if thinking_config else None, cot_tier_seen),
    )


def agreement_rate(endpoint_id: int, probe_prompt_id: int, since_t0: bool = True) -> float | None:
    """Per-prompt agreement against T0: the metric our per-item store is uniquely
    positioned to compute and a leaderboard cannot.

    Pairing the same prompt against ITSELF across days is what removes
    prompt-difficulty variance -- the reason a 10-sample daily probe is
    informative at all.
    """
    rows = db.fetchall(
        """WITH baseline AS (
             SELECT answer_sha, count(*) n FROM probe_result
             WHERE endpoint_id = %s AND probe_prompt_id = %s AND is_t0
             GROUP BY 1),
           recent AS (
             SELECT answer_sha, count(*) n FROM probe_result
             WHERE endpoint_id = %s AND probe_prompt_id = %s AND NOT is_t0
               AND at > now() - interval '1 day'
             GROUP BY 1)
           SELECT coalesce(sum(least(b.n, r.n)),0)::float AS overlap,
                  (SELECT sum(n) FROM recent)::float AS total
           FROM baseline b FULL JOIN recent r USING (answer_sha)""",
        (endpoint_id, probe_prompt_id, endpoint_id, probe_prompt_id),
    )
    if not rows or not rows[0]["total"]:
        return None
    return rows[0]["overlap"] / rows[0]["total"]


def bootstrap(version: str = "v1") -> dict:
    """Create, seed and seal the day-one probe set. Idempotent."""
    ps = create(version)
    n = seed(ps.id) if not ps.sealed else 0
    seal(ps.id)
    return {"probe_set_id": ps.id, "version": version, "prompts": n or ps.n_prompts,
            "endpoints_missing_t0": len(endpoints_missing_t0())}


def new_run_id() -> str:
    return str(uuid.uuid4())
