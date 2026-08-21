"""Graders, in the plan's strict order of preference.

    executable    (tests pass, SQL matches, schema validates)
        -> programmatic  (exact match, F1, needle recall)
            -> LLM judge   (open-ended ONLY)

Always in that order. A judge is the last resort, not the default, because
position bias has NOT been fixed by frontier models: a 2026 study across 21
judges and ~541,000 judgments found production judges with test-retest
reliability above 0.95 sitting alongside position bias above 0.10. Reproducibility
is not validity.

Cautionary tale kept in mind throughout: SciCode sat at ~60% across frontier
models and was read as unsaturated headroom. An expert audit found 263 defects,
192 of which REJECTED CORRECT SOLUTIONS, and fixing them lifted accuracy to
84-98%. The plateau was the instrument. So `validate_grader` exists, and a
suspiciously flat ceiling is treated as a harness bug until proven otherwise.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class Grade:
    score: float
    passed: bool
    detail: str = ""
    # Set when the GRADER failed rather than the answer -- a sandbox that would
    # not start is a harness_error, and scoring it 0.0 quietly defames the model.
    grader_failed: bool = False


# --- executable ---------------------------------------------------------------


def grade_unit_tests(runner_result: dict) -> Grade:
    """code_gen. Binary and uncheatable -- the tests either pass or they don't.

    `runner_result` comes from the SANDBOX, never from this process. Every eval
    framework executes arbitrary grader code, so this must not run on the host
    holding provider keys with live money attached.
    """
    if runner_result.get("infrastructure_error"):
        return Grade(0.0, False, str(runner_result["infrastructure_error"]), grader_failed=True)
    total = runner_result.get("total") or 0
    if total == 0:
        # No tests collected is a broken fixture, not a failed answer.
        return Grade(0.0, False, "no tests collected", grader_failed=True)
    passed = runner_result.get("passed") or 0
    return Grade(passed / total, passed == total, f"{passed}/{total} tests passed")


def grade_sql(actual_rows: Sequence[Sequence] | None, golden_rows: Sequence[Sequence],
              *, ordered: bool = False, error: str | None = None) -> Grade:
    """sql. Exact against a golden resultset.

    Row order is only compared when the query actually specifies one: penalising
    a correct query for returning rows in a different order is precisely the
    class of grader defect that made SciCode look unsaturated.
    """
    if error:
        # A syntax error IS the model's fault; a connection failure is ours.
        harness = any(s in error.lower() for s in ("could not connect", "timeout", "no such file"))
        return Grade(0.0, False, error, grader_failed=harness)
    if actual_rows is None:
        return Grade(0.0, False, "no resultset returned")

    def norm(rows):
        out = [tuple(_scalar(c) for c in r) for r in rows]
        return out if ordered else sorted(out)

    ok = norm(actual_rows) == norm(golden_rows)
    return Grade(1.0 if ok else 0.0, ok,
                 "exact match" if ok else f"{len(actual_rows)} rows vs {len(golden_rows)} golden")


def _scalar(v: Any) -> Any:
    # Float equality across drivers is a grader defect waiting to happen.
    if isinstance(v, float):
        return round(v, 6)
    return v


def grade_json_schema(text: str, schema: dict, *, expected: dict | None = None) -> Grade:
    """structured_extract. Schema validity FIRST, then field F1.

    Kept separate on purpose: a schema failure is `schema_invalid` (its own
    outcome bucket) while a valid document with wrong values is a genuine partial
    score. Collapsing them hides silent schema drift, which is the exact failure
    this task type exists to catch.
    """
    try:
        parsed = json.loads(_strip_fences(text))
    except ValueError as exc:
        return Grade(0.0, False, f"not valid JSON: {exc}")

    missing = [k for k in (schema.get("required") or []) if k not in parsed]
    if missing:
        return Grade(0.0, False, f"missing required fields: {', '.join(missing)}")

    if expected is None:
        return Grade(1.0, True, "schema valid")

    tp = sum(1 for k, v in expected.items() if k in parsed and parsed[k] == v)
    precision = tp / len(parsed) if parsed else 0.0
    recall = tp / len(expected) if expected else 0.0
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return Grade(f1, f1 >= 0.999, f"field F1 {f1:.3f} ({tp}/{len(expected)} exact)")


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def _strip_fences(text: str) -> str:
    m = _FENCE.match(text or "")
    return m.group(1) if m else (text or "")


# --- programmatic --------------------------------------------------------------


def grade_exact_label(text: str, label: str, allowed: Sequence[str]) -> Grade:
    """classify_route. The cheap-tier qualifier, so the grader must be strict."""
    got = (text or "").strip().strip(".").lower()
    if got not in {a.lower() for a in allowed}:
        return Grade(0.0, False, f"not one of the allowed labels: {got!r}")
    ok = got == label.lower()
    return Grade(1.0 if ok else 0.0, ok, f"got {got!r}, wanted {label.lower()!r}")


def grade_seeded_bugs(found: Sequence[str], seeded: Sequence[str],
                      total_lines_flagged: int) -> Grade:
    """code_review. Recall on seeded bugs MINUS a false-positive penalty.

    Measures precision, not verbosity: without the penalty the winning strategy
    is to flag every line, and a reviewer that flags everything has told you
    nothing.
    """
    seeded_set = {s.lower() for s in seeded}
    hits = sum(1 for f in found if f.lower() in seeded_set)
    recall = hits / len(seeded) if seeded else 0.0
    false_positives = max(0, total_lines_flagged - hits)
    penalty = false_positives / max(total_lines_flagged, 1)
    score = max(0.0, recall - 0.5 * penalty)
    return Grade(score, score >= 0.8,
                 f"recall {recall:.2f}, {false_positives} false positives")


def grade_needle_recall(text: str, needles: Sequence[str]) -> Grade:
    """long_summarize, first half. Deterministic, and it runs BEFORE any judge --
    a summary that dropped the needles does not need a faithfulness opinion."""
    body = (text or "").lower()
    hits = sum(1 for n in needles if n.lower() in body)
    r = hits / len(needles) if needles else 0.0
    return Grade(r, r >= 0.9, f"{hits}/{len(needles)} needles recalled")


def grade_goal_state(final_state: dict, goal: dict, n_calls: int, max_calls: int) -> Grade:
    """tool_loop. Reached the goal state in <= N calls. Multi-turn is where models
    really differ, and an unbounded loop is how one eval burns thousands."""
    if n_calls > max_calls:
        return Grade(0.0, False, f"exceeded the call ceiling ({n_calls} > {max_calls})")
    ok = all(final_state.get(k) == v for k, v in goal.items())
    return Grade(1.0 if ok else 0.0, ok,
                 "goal reached" if ok else "goal state not reached")


# --- judge ---------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeConfig:
    """A judge used properly, or not at all."""

    judge_model: str
    judge_family: str
    rubric_version: str
    # Run BOTH orderings on every pair and score inconsistent pairs as ties.
    both_orderings: bool = True
    # Normalized length difference plus header, bold and list counts, applied as
    # regression covariates. It materially reorders results.
    style_control: bool = True


def judge_is_eligible(cfg: JudgeConfig, family_a: str, family_b: str) -> tuple[bool, str]:
    """The judge family must be DISJOINT from both candidates.

    Self-preference bias was measured at roughly +10 points for one family on its
    own outputs and +25 for another, and there is no prompt-level fix. This is a
    hard eligibility check, not a warning.
    """
    if cfg.judge_family in (family_a, family_b):
        return False, f"judge family {cfg.judge_family!r} judges its own output"
    return True, ""


def resolve_pairwise(order_ab: str, order_ba: str) -> str:
    """Score a pair from BOTH orderings. Inconsistent pairs are TIES.

    Position bias above 0.10 sits happily alongside test-retest reliability above
    0.95 -- a judge can be perfectly self-consistent and consistently wrong, so
    consistency across orderings is the only usable check.
    """
    flip = {"a": "b", "b": "a", "tie": "tie"}
    if order_ab == flip.get(order_ba, "tie"):
        return order_ab
    return "tie"


def cohens_kappa(judge: Sequence[str], human: Sequence[str]) -> float:
    """Validate a judge against human labels with kappa, NOT raw agreement.

    Raw exact-match overstates by 33-41 percentage points: an "85% agreement"
    judge is routinely a kappa ~= 0.45 judge, which is barely better than the
    label distribution alone.
    """
    if not judge or len(judge) != len(human):
        return 0.0
    n = len(judge)
    observed = sum(1 for a, b in zip(judge, human) if a == b) / n
    labels = set(judge) | set(human)
    expected = sum(
        (judge.count(l) / n) * (human.count(l) / n) for l in labels
    )
    if expected >= 1.0:
        return 0.0
    return (observed - expected) / (1 - expected)


# --- grader validation ---------------------------------------------------------


def validate_grader(grader: Callable[[Any], Grade], known_good: Sequence[Any],
                    known_bad: Sequence[Any]) -> dict:
    """Run the grader against solutions known to be correct and known to be wrong.

    192 of SciCode's 263 defects REJECTED CORRECT SOLUTIONS, across 91% of its
    main problems. A grader that fails a known-good solution is a bug found for
    free here rather than a fake plateau discovered a year later.
    """
    false_rejections = [i for i, case in enumerate(known_good) if not grader(case).passed]
    false_accepts = [i for i, case in enumerate(known_bad) if grader(case).passed]
    return {
        "false_rejections": false_rejections,
        "false_accepts": false_accepts,
        "valid": not false_rejections and not false_accepts,
    }


def suspicious_ceiling(scores_by_endpoint: dict[str, float], window: float = 0.05) -> bool:
    """A flat ceiling across models of very different capability is a bug in the
    instrument until proven otherwise. Returns True when it should be investigated
    before the numbers are believed."""
    if len(scores_by_endpoint) < 4:
        return False
    values = list(scores_by_endpoint.values())
    return (max(values) - min(values)) < window and max(values) < 0.85
