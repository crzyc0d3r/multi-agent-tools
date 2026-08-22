"""Silent-failure cases for the Not-verified close-out.

No database, no network. The live paths sit behind keys and --live flags.
"""

from pathlib import Path

import pytest

from switchboard.catalog.litellm_register import (
    RegisterError,
    build_model_new_payload,
    existing_model_names,
    litellm_model_id,
)
from switchboard.catalog.sources import RawCatalog, parse_anthropic, parse_openai
from switchboard.catalog.verify import check_anthropic, check_openai, load_raw
from switchboard.harness.dispatch import DispatchRefused, refuse_if_too_large
from switchboard.harness.local_grade import grade_case
from switchboard.harness.samples import writer_row_from_sample, writer_rows_from_samples
from switchboard.harness.seed_cases import prompt_sha, seed_definitions
from switchboard.harness.smokes import sse_usage_present, thinking_display_body
from switchboard.harness.writer import Provenance, write_samples
from switchboard.keys import MissingKey, eval_key, present, require
from switchboard.probes.compat import (
    advertised_surfaces,
    interpret_status,
    live_surfaces_from_results,
    plan_probes,
)
from switchboard.probes.runner import plan_t0

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "catalog"


# --- keys -------------------------------------------------------------------


def test_require_names_the_var_and_never_needs_the_value():
    with pytest.raises(MissingKey, match="NO_SUCH_KEY"):
        require("NO_SUCH_KEY", why="test", environ={})


def test_eval_key_refuses_to_equal_the_master_key():
    with pytest.raises(MissingKey, match="equals LITELLM_MASTER_KEY"):
        eval_key(environ={"LITELLM_EVAL_KEY": "sk-same", "LITELLM_MASTER_KEY": "sk-same"})


def test_eval_key_accepts_transport_alias():
    assert eval_key(environ={"TRANSPORT_API_KEY": "sk-eval", "LITELLM_MASTER_KEY": "sk-master"}) == "sk-eval"


def test_present_is_false_for_whitespace():
    assert not present("X", {"X": "   "})


# --- LiteLLM register helper ------------------------------------------------


def test_litellm_payload_uses_os_environ_placeholder_not_a_raw_secret():
    payload = build_model_new_payload({
        "id": 7,
        "provider": "openrouter",
        "provider_model_id": "anthropic/claude-sonnet-4",
        "api_path": "/v1/chat/completions",
    })
    assert payload["model_name"] == "anthropic/claude-sonnet-4"
    assert payload["litellm_params"]["model"] == "openrouter/anthropic/claude-sonnet-4"
    assert payload["litellm_params"]["api_key"] == "os.environ/OPENROUTER_API_KEY"
    assert "sk-" not in str(payload)


def test_litellm_vercel_uses_documented_prefix_and_env_name():
    payload = build_model_new_payload({
        "provider": "vercel",
        "provider_model_id": "openai/gpt-4o",
        "api_path": "/v1/chat/completions",
    })
    assert payload["litellm_params"]["model"] == "vercel_ai_gateway/openai/gpt-4o"
    assert payload["litellm_params"]["api_key"] == "os.environ/VERCEL_AI_GATEWAY_API_KEY"


def test_unknown_provider_is_refused_rather_than_guessed():
    with pytest.raises(RegisterError, match="no documented LiteLLM prefix"):
        litellm_model_id("together", "foo")


def test_model_info_parser_reads_data_list():
    names = existing_model_names({
        "data": [
            {"model_name": "a"},
            {"model_info": {"id": "b"}},
            {"unrelated": 1},
        ]
    })
    assert names == {"a", "b"}


# --- writer join key --------------------------------------------------------


def test_write_samples_skips_rows_without_test_case_id(monkeypatch):
    """An unattributable row would corrupt the per-item bootstrap. Skip, loudly counted."""
    written = []
    monkeypatch.setattr(
        "switchboard.harness.writer.db.execute",
        lambda sql, params: written.append(params),
    )
    stats = write_samples(
        [
            {"score": 1.0, "response": {"choices": [{"finish_reason": "stop",
                                                      "message": {"content": "ok"}}]}},
            {"test_case_id": 11, "sample_idx": 0,
             "response": {"choices": [{"finish_reason": "stop",
                                       "message": {"content": "ok"}}]}},
        ],
        run_id="00000000-0000-0000-0000-000000000001",
        endpoint_id=1,
        provenance=Provenance(
            access_path="litellm",
            provider_model_id="m",
            api_path="/v1/chat/completions",
            lane="normalized",
            prompt_template_sha="abc",
        ),
    )
    assert stats.skipped_no_case == 1
    assert stats.written == 1
    assert written[0]["test_case_id"] == 11


def test_samples_df_mapper_drops_the_join_when_metadata_is_missing():
    rows = writer_rows_from_samples([{"output": "hello", "score": 1.0}])
    assert "test_case_id" not in rows[0]


def test_samples_df_mapper_reads_test_case_id_from_metadata():
    row = writer_row_from_sample({
        "metadata": {"test_case_id": 42},
        "epoch": 2,
        "output": "Ada Lovelace",
        "score": 0.5,
    })
    assert row["test_case_id"] == 42
    assert row["sample_idx"] == 2
    assert row["response"]["choices"][0]["message"]["content"] == "Ada Lovelace"


# --- seed cases -------------------------------------------------------------


def test_seed_set_is_a_handful_and_hashes_are_unique():
    defs = seed_definitions()
    assert 4 <= len(defs) <= 12
    shas = {(d["prompt_sha"], d["task_type_id"]) for d in defs}
    assert len(shas) == len(defs)
    assert {d["task_type_id"] for d in defs} >= {
        "code_gen", "sql", "structured_extract", "classify_route",
    }
    assert all(d["split"] == "frozen" for d in defs)
    assert prompt_sha(defs[0]["prompt"]) == defs[0]["prompt_sha"]


def test_first_slice_graders_do_not_exec_model_code():
    ok = {"choices": [{"message": {"content": "def add(a, b):\n    return a + b\n"}}]}
    g = grade_case("code_gen", {"kind": "unit_tests", "entry": "add", "compile_only": True}, ok)
    assert g.passed
    bad = {"choices": [{"message": {"content": "DROP TABLE students; SELECT 1"}}]}
    g2 = grade_case("sql", {"kind": "sql", "golden": [[1]], "setup": ""}, bad)
    assert not g2.passed


def test_classify_and_extract_seed_graders():
    g = grade_case("classify_route", {"label": "sql", "allowed": ["sql", "code_gen"]},
                   {"choices": [{"message": {"content": "sql"}}]})
    assert g.passed
    g = grade_case("structured_extract",
                   {"schema": {"required": ["name"]}, "expected": {"name": "Ada"}},
                   {"choices": [{"message": {"content": '{"name": "Ada"}'}}]})
    assert g.passed


# --- dispatch refuse-large --------------------------------------------------


def test_dispatch_refuses_a_catalog_sized_grid():
    with pytest.raises(DispatchRefused, match="First slice"):
        refuse_if_too_large(n_endpoints=20, n_cases=8, k=3, allow_full=False)
    refuse_if_too_large(n_endpoints=2, n_cases=8, k=3, allow_full=False)


def test_harness_cli_refuses_dispatch_without_a_limit():
    from switchboard.harness.run import main

    assert main(["--kind", "smoke", "--dispatch"]) == 2


# --- compat writer ----------------------------------------------------------


def test_xai_advertises_both_surfaces():
    paths = advertised_surfaces("xai", "/v1/chat/completions")
    assert "/v1/chat/completions" in paths
    assert "/v1/responses" in paths


def test_compat_status_401_is_live_404_is_gone():
    """A retired path 404s. Auth-required is still a live surface."""
    assert interpret_status(401) is True
    assert interpret_status(405) is True
    assert interpret_status(404) is False
    assert interpret_status(410) is False
    assert interpret_status(None) is False
    assert interpret_status(503) is True


def test_compat_plan_is_pure_and_skips_unknown_providers():
    planned = plan_probes([
        {"id": 1, "provider": "xai", "api_path": "/v1/chat/completions"},
        {"id": 2, "provider": "unknown-host", "api_path": "/v1/chat/completions"},
    ])
    assert all(p["provider"] == "xai" for p in planned)
    assert {p["check_name"] for p in planned} == {"/v1/chat/completions", "/v1/responses"}


def test_live_surfaces_are_the_union_of_passing_checks():
    got = live_surfaces_from_results([
        {"provider": "xai", "check_name": "/v1/chat/completions", "passed": False},
        {"provider": "xai", "check_name": "/v1/responses", "passed": True},
        {"provider": "openai", "check_name": "/v1/chat/completions", "passed": True},
    ])
    assert got["xai"] == ["/v1/responses"]
    assert got["openai"] == ["/v1/chat/completions"]


# --- T0 runner dry-run grid -------------------------------------------------


def test_t0_plan_is_limit_times_prompts_times_samples():
    planned = plan_t0(
        endpoint_ids=[10, 11],
        prompts=[{"id": 1, "kind": "identity"}, {"id": 2, "kind": "metadata"}],
        samples_per_prompt=1,
    )
    assert len(planned) == 4
    assert {p["endpoint_id"] for p in planned} == {10, 11}
    assert all(p["sample_idx"] == 0 for p in planned)


# --- parsers against documented fixtures ------------------------------------


def test_anthropic_zero_max_input_tokens_falls_back():
    """The documented example shows max_input_tokens: 0 -- a placeholder."""
    raw = load_raw(FIXTURES / "anthropic_documented.json", "anthropic")
    report = check_anthropic(raw)
    assert "claude-opus-5" in report["documented_zero_ids"]
    assert "claude-opus-5" in report["fallback_ctx_used"]
    rows = parse_anthropic(raw)
    by_id = {p.provider_model_id: p for p in rows}
    assert by_id["claude-opus-5"].ctx_in == 200_000
    assert by_id["claude-sonnet-4"].ctx_in == 200_000
    assert by_id["claude-opus-5"].api_path == "/v1/messages"


def test_openai_keeps_gpt_family_and_drops_the_rest():
    raw = load_raw(FIXTURES / "openai_documented.json", "openai")
    report = check_openai(raw)
    assert report["kept"] == 3
    assert "dall-e-3" in report["dropped_non_gpt"]
    ids = {p.provider_model_id for p in parse_openai(raw)}
    assert ids == {"gpt-4o", "o3", "chatgpt-4o-latest"}


# --- section 12 helpers -----------------------------------------------------


def test_sse_usage_detects_include_usage_chunk():
    assert sse_usage_present([
        'data: {"choices":[{"delta":{"content":"ok"}}]}',
        'data: {"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}',
        "data: [DONE]",
    ])
    assert not sse_usage_present([
        'data: {"choices":[{"delta":{"content":"ok"}}]}',
        "data: [DONE]",
    ])


def test_thinking_display_request_asks_for_summarized():
    body = thinking_display_body()
    assert body["thinking"]["display"] == "summarized"
