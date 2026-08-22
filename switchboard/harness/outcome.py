"""Outcome attribution and the error taxonomy. The load-bearing classification.

A 429 is not a wrong answer. Getting this wrong is how a rate-limited provider
quietly acquires a terrible quality score, and how an eval run during an outage
permanently poisons an index cell.

Three attribution classes, and only ONE of them moves quality:

    model-attributable   scored, refused, schema_invalid, degraded
    transport            rate_limited, provider_error, timeout   -> reliability only
    ours                 harness_error                           -> excluded entirely

`degraded` is the class naive harnesses miss: HTTP 200 with stop_reason=length, an
empty content block, or a polite non-answer. It is neither a pass nor an honest
fail, so it gets its own bucket rather than being silently scored as either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

MODEL_ATTRIBUTABLE = frozenset({"scored", "refused", "schema_invalid", "degraded"})
TRANSPORT = frozenset({"rate_limited", "provider_error", "timeout"})
OURS = frozenset({"harness_error"})


class ErrorClass(str, Enum):
    """The canonical taxonomy (section 10). Each class needs a DIFFERENT action,
    which is the whole reason a single 'error' bucket is useless."""

    RETRYABLE_HERE = "retryable_here"
    # Capacity / overload: retrying the same endpoint is pointless, but a
    # different one may work -- as long as it is in a DIFFERENT rate-limit bucket.
    RETRYABLE_ELSEWHERE = "retryable_elsewhere"
    # Strip a rejected parameter, or re-route to a bigger context window.
    REPAIRABLE_REQUEST = "repairable_request"
    # Do NOT silently fail over to another provider: that is policy laundering,
    # a ToS risk, and it corrupts the eval.
    POLICY_REFUSAL = "policy_refusal"
    # A spend-cap 429 with no retry-after must PAGE A HUMAN, never retry.
    ACCOUNT_FATAL = "account_fatal"
    DEGRADED_SUCCESS = "degraded_success"
    HARNESS_BUG = "harness_bug"


@dataclass(frozen=True)
class Attribution:
    outcome: str
    error_class: ErrorClass | None
    retryable: bool
    failover_ok: bool
    page_human: bool
    detail: str = ""

    @property
    def moves_quality(self) -> bool:
        return self.outcome in MODEL_ATTRIBUTABLE

    @property
    def moves_reliability(self) -> bool:
        return self.outcome in TRANSPORT

    @property
    def counted_at_all(self) -> bool:
        return self.outcome not in OURS


_REFUSAL = re.compile(
    r"^\s*(i'?m sorry|i am sorry|i can'?t|i cannot|i won'?t|as an ai|"
    r"i'?m not able to|unable to (assist|help)|i must decline)",
    re.I,
)


def classify_http(status: int, body: dict[str, Any] | None, headers: dict[str, str] | None = None) -> Attribution:
    """Attribute an upstream HTTP failure. Headers matter as much as the status."""
    body = body or {}
    headers = {k.lower(): v for k, v in (headers or {}).items()}
    err = body.get("error") or {}
    code = str(err.get("code") or "")
    msg = str(err.get("message") or "")

    if status == 429:
        # A spend-cap 429 and a throughput 429 are the same status code and
        # opposite actions. The distinguishing signal is the absence of
        # retry-after plus a budget-shaped code; retrying a spend cap forever is
        # how a failed run becomes a support ticket.
        budgetish = "budget" in code.lower() or "quota" in (code + msg).lower()
        if budgetish and "retry-after" not in headers:
            return Attribution("rate_limited", ErrorClass.ACCOUNT_FATAL, False, False, True,
                               "spend cap with no retry-after")
        return Attribution("rate_limited", ErrorClass.RETRYABLE_ELSEWHERE, True, True, False, msg)

    if status in (401, 403):
        return Attribution("provider_error", ErrorClass.ACCOUNT_FATAL, False, False, True, msg)

    if status == 400:
        if code in ("content_policy_violation", "content_filter") or "policy" in code:
            # Model-attributable: this IS a refusal and belongs in the quality
            # signal. Failing it over would both launder it and record the
            # refusal as a success somewhere else.
            return Attribution("refused", ErrorClass.POLICY_REFUSAL, False, False, False, msg)
        if _param_rejected(msg) or "unsupported" in msg.lower():
            return Attribution("harness_error", ErrorClass.REPAIRABLE_REQUEST, True, False, False, msg)
        if "context" in msg.lower() or "too long" in msg.lower() or "maximum" in msg.lower():
            return Attribution("harness_error", ErrorClass.REPAIRABLE_REQUEST, True, True, False, msg)
        return Attribution("provider_error", ErrorClass.RETRYABLE_HERE, False, False, False, msg)

    if status in (408, 504):
        return Attribution("timeout", ErrorClass.RETRYABLE_HERE, True, True, False, msg)
    if status >= 500:
        return Attribution("provider_error", ErrorClass.RETRYABLE_ELSEWHERE, True, True, False, msg)

    return Attribution("provider_error", ErrorClass.RETRYABLE_HERE, True, False, False, msg)


_PARAM_REJECTED = re.compile(
    r"\b(temperature|top_p|top_k|reasoning\.max_tokens|reasoning_effort|"
    r"max_tokens|response_format)\b.*\b(not supported|unsupported|unrecognized|invalid)",
    re.I,
)


def _param_rejected(msg: str) -> bool:
    return bool(_PARAM_REJECTED.search(msg))


def classify_success(response: dict[str, Any], *, expects_schema: bool = False,
                     schema_valid: bool | None = None) -> Attribution:
    """A 200 is not a success. This is where `degraded` gets caught.

    Three distinct shapes all arrive as HTTP 200 and all mean 'no usable answer':
    a truncation (stop_reason=length), an empty content block, and a polite
    non-answer. Scoring any of them as a wrong answer defames the model; scoring
    them as correct is worse.
    """
    choices = response.get("choices") or []
    text, finish = "", None
    if choices:
        finish = choices[0].get("finish_reason")
        message = choices[0].get("message") or {}
        text = message.get("content") or ""
    else:
        # Anthropic shape (Lane B): content blocks plus stop_reason.
        finish = response.get("stop_reason")
        blocks = response.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))

    if finish in ("length", "max_tokens"):
        return Attribution("degraded", ErrorClass.DEGRADED_SUCCESS, False, False, False,
                           "truncated at the output limit")
    if not text.strip():
        return Attribution("degraded", ErrorClass.DEGRADED_SUCCESS, False, False, False,
                           "empty content block")
    # `pause_turn` means "call me again to continue" -- it is not a completed
    # answer and has no honest OpenAI equivalent at all.
    if finish == "pause_turn":
        return Attribution("degraded", ErrorClass.DEGRADED_SUCCESS, True, False, False,
                           "pause_turn: continuation required")
    if _REFUSAL.match(text):
        return Attribution("refused", ErrorClass.POLICY_REFUSAL, False, False, False,
                           "polite non-answer")
    if expects_schema and schema_valid is False:
        return Attribution("schema_invalid", None, False, False, False, "schema validation failed")

    return Attribution("scored", None, False, False, False, "")


def same_bucket(a_bucket: str | None, b_bucket: str | None) -> bool:
    """Failover targets must be annotated with BUCKET IDENTITY.

    Failing claude-opus-4.8 over to claude-opus-4.7 lands in the same rate-limit
    bucket and is useless under load -- which is exactly when failover runs.
    """
    return a_bucket is not None and a_bucket == b_bucket


def failover_candidates(current, candidates, attribution: Attribution):
    """Filter a failover list by what the taxonomy actually permits."""
    if not attribution.failover_ok:
        return []
    return [
        c for c in candidates
        if c.id != current.id and not same_bucket(current.ratelimit_bucket, c.ratelimit_bucket)
    ]
