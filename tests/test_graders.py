"""Graders, and the judge discipline.

The point of these tests is the SciCode lesson: a grader that rejects correct
solutions produces a fake plateau that reads as "unsaturated headroom" for a year.
Most of what follows checks that a correct answer is not marked wrong.
"""

import pytest

from switchboard.harness.graders import (
    JudgeConfig,
    cohens_kappa,
    grade_exact_label,
    grade_json_schema,
    grade_needle_recall,
    grade_seeded_bugs,
    grade_sql,
    grade_unit_tests,
    judge_is_eligible,
    resolve_pairwise,
    suspicious_ceiling,
    validate_grader,
)


def test_a_broken_sandbox_is_a_harness_error_not_a_zero():
    """Scoring an infrastructure failure 0.0 quietly defames the model -- and it
    is indistinguishable afterwards from a genuinely wrong answer."""
    g = grade_unit_tests({"infrastructure_error": "container failed to start"})
    assert g.grader_failed and not g.passed


def test_no_tests_collected_is_a_broken_fixture_not_a_failed_answer():
    assert grade_unit_tests({"total": 0, "passed": 0}).grader_failed


def test_partial_test_pass_is_a_partial_score():
    g = grade_unit_tests({"total": 10, "passed": 7})
    assert g.score == 0.7 and not g.passed


def test_sql_row_order_is_only_compared_when_the_query_asked_for_one():
    """Penalising a correct query for row order is exactly the class of defect
    that made SciCode look unsaturated."""
    golden = [(1, "a"), (2, "b")]
    shuffled = [(2, "b"), (1, "a")]
    assert grade_sql(shuffled, golden, ordered=False).passed
    assert not grade_sql(shuffled, golden, ordered=True).passed


def test_sql_float_noise_across_drivers_does_not_fail_a_correct_query():
    assert grade_sql([(1.0000000001,)], [(1.0,)]).passed


def test_a_connection_failure_is_ours_a_syntax_error_is_the_models():
    assert grade_sql(None, [], error="could not connect to server").grader_failed
    assert not grade_sql(None, [], error='syntax error at or near "SELCT"').grader_failed


def test_json_fenced_in_markdown_still_validates():
    """Refusing a fenced block grades formatting habits, not extraction."""
    g = grade_json_schema('```json\n{"id": 7}\n```', {"required": ["id"]}, expected={"id": 7})
    assert g.passed and g.score == 1.0


def test_schema_failure_and_wrong_values_are_different_results():
    """A schema failure is its own outcome bucket; a valid document with wrong
    values is a genuine partial score. Collapsing them hides schema drift."""
    invalid = grade_json_schema("{not json", {"required": ["id"]})
    wrong = grade_json_schema('{"id": 9}', {"required": ["id"]}, expected={"id": 7})
    assert invalid.score == 0.0 and "not valid JSON" in invalid.detail
    assert wrong.score == 0.0 and not wrong.passed and "F1" in wrong.detail


def test_field_f1_gives_partial_credit_on_partial_extraction():
    g = grade_json_schema('{"a": 1, "b": 2}', {"required": []}, expected={"a": 1, "b": 99})
    assert 0.0 < g.score < 1.0


def test_code_review_penalises_flagging_everything():
    """Without the false-positive penalty the winning strategy is to flag every
    line, and a reviewer that flags everything has told you nothing."""
    precise = grade_seeded_bugs(found=["bug1", "bug2"], seeded=["bug1", "bug2"],
                               total_lines_flagged=2)
    shotgun = grade_seeded_bugs(found=["bug1", "bug2"], seeded=["bug1", "bug2"],
                               total_lines_flagged=40)
    assert precise.score == 1.0
    assert shotgun.score < 0.6


def test_tool_loop_respects_the_call_ceiling():
    """Agentic evals need ceilings or one loop burns thousands."""
    from switchboard.harness.graders import grade_goal_state

    reached = {"status": "done"}
    assert grade_goal_state(reached, {"status": "done"}, n_calls=5, max_calls=10).passed
    assert not grade_goal_state(reached, {"status": "done"}, n_calls=99, max_calls=10).passed


def test_label_outside_the_allowed_set_scores_zero():
    assert not grade_exact_label("maybe billing?", "billing", ["billing", "technical"]).passed
    assert grade_exact_label(" Billing.", "billing", ["billing", "technical"]).passed


def test_needle_recall_runs_before_any_judge():
    g = grade_needle_recall("the report mentions Q3 revenue and the Lisbon office",
                            ["Q3 revenue", "Lisbon"])
    assert g.passed and g.score == 1.0


# --- judge discipline ---------------------------------------------------------


def test_a_judge_may_not_score_its_own_family():
    """Self-preference bias was measured at roughly +10 points for one family on
    its own outputs and +25 for another. There is no prompt-level fix."""
    cfg = JudgeConfig("claude-opus-5", "claude", "v1")
    ok, why = judge_is_eligible(cfg, "claude", "gpt")
    assert not ok and "own output" in why
    assert judge_is_eligible(cfg, "gpt", "gemini")[0]


def test_inconsistent_orderings_score_as_a_tie():
    """A judge can be perfectly self-consistent and consistently wrong, so
    agreement across orderings is the only usable check."""
    assert resolve_pairwise("a", "b") == "a"      # consistent: A wins both ways
    assert resolve_pairwise("a", "a") == "tie"    # position bias, not a result
    assert resolve_pairwise("b", "a") == "b"


def test_kappa_is_far_below_raw_agreement_on_a_skewed_label_set():
    """Raw exact-match overstates by 33-41 percentage points: an '85% agreement'
    judge is routinely a kappa ~= 0.45 judge."""
    human = ["a"] * 85 + ["b"] * 15
    judge = ["a"] * 100
    raw = sum(1 for x, y in zip(judge, human) if x == y) / len(human)
    k = cohens_kappa(judge, human)
    assert raw == 0.85
    assert k < 0.05  # agrees 85% of the time and carries no information at all


# --- the SciCode lesson -------------------------------------------------------


def test_grader_validation_catches_a_grader_that_rejects_correct_solutions():
    """192 of SciCode's 263 defects rejected CORRECT solutions across 91% of its
    main problems, and the resulting plateau read as real headroom for a year."""
    def strict_grader(case):
        # Demands exact row order even though the question never specified one.
        return grade_sql(case, [(1, "a"), (2, "b")], ordered=True)

    report = validate_grader(
        strict_grader,
        known_good=[[(1, "a"), (2, "b")], [(2, "b"), (1, "a")]],
        known_bad=[[(3, "c")]],
    )
    assert report["false_rejections"] == [1]
    assert not report["valid"]


def test_a_flat_ceiling_across_unequal_models_is_flagged_for_investigation():
    """Treat any suspiciously flat ceiling as a bug in the harness until proven
    otherwise -- the plateau was the instrument, not the models."""
    assert suspicious_ceiling({"frontier": 0.60, "high": 0.59, "mid": 0.58, "cheap": 0.57})
    assert not suspicious_ceiling({"frontier": 0.92, "high": 0.81, "mid": 0.64, "cheap": 0.41})
    # A high flat band is saturation, a different problem with a different fix.
    assert not suspicious_ceiling({"a": 0.97, "b": 0.96, "c": 0.97, "d": 0.98})
