"""inspect_ai Task + generate() pointed at the LiteLLM transport.

Documented wiring (inspect_ai 0.3, https://inspect.aisi.org.uk):

    from inspect_ai import Task, eval
    from inspect_ai.model import get_model
    from inspect_ai.solver import generate
    from inspect_ai.analysis import samples_df

    eval(task, model=get_model("openai/<name>", base_url="http://host:4001/v1",
                               api_key=EVAL_KEY))

    samples_df(logs)   # one row per sample

The openai/ prefix is Inspect's OpenAI-compatible provider. LiteLLM speaks that
wire at TRANSPORT_BASE_URL/v1. api_key is the eval virtual key, passed into
get_model so we never overwrite OPENAI_API_KEY in the process environment.

This module imports inspect_ai only inside the run function so `pytest tests/`
(requirements-dev, no inspect-ai) stays offline.
"""

from __future__ import annotations

from typing import Any

from switchboard.harness.samples import writer_rows_from_samples
from switchboard.harness.transport_call import transport_v1
from switchboard.keys import eval_key


class InspectUnavailable(RuntimeError):
    pass


def inspect_available() -> bool:
    try:
        import inspect_ai  # noqa: F401
        return True
    except ImportError:
        return False


def openai_compat_base(transport_base: str | None = None) -> str:
    """OpenAI SDK / inspect_ai want a base that already includes /v1."""
    root = transport_v1(transport_base)
    return root if root.endswith("/v1") else f"{root}/v1"


def run_inspect(
    cases: list[dict],
    *,
    model_name: str,
    k_samples: int,
    base_url: str | None = None,
    api_key: str | None = None,
) -> list[dict]:
    """Build a Task from seeded cases, eval k epochs, map samples_df -> writer rows."""
    try:
        from inspect_ai import Task, eval as inspect_eval
        from inspect_ai.dataset import Sample
        from inspect_ai.model import get_model
        from inspect_ai.solver import generate
    except ImportError as exc:
        raise InspectUnavailable(
            "inspect_ai is not installed in this environment. The harness image "
            "has it (requirements-harness.txt). On the host: pip install -r "
            "requirements-harness.txt, or use the HTTP transport path."
        ) from exc

    key = api_key if api_key is not None else eval_key()
    samples = []
    for case in cases:
        prompt = case["prompt"]
        if isinstance(prompt, str):
            text = prompt
        else:
            msgs = (prompt or {}).get("messages") or []
            text = msgs[-1]["content"] if msgs else ""
        samples.append(Sample(
            input=text,
            id=str(case["id"]),
            metadata={"test_case_id": case["id"], "task_type_id": case["task_type_id"]},
        ))

    model = get_model(
        f"openai/{model_name}",
        base_url=openai_compat_base(base_url),
        api_key=key,
    )
    task = Task(dataset=samples, solver=generate())
    logs = inspect_eval(task, model=model, epochs=k_samples)
    return samples_to_writer_rows(logs)


def samples_to_writer_rows(logs: Any) -> list[dict]:
    """samples_df(logs) if inspect_ai.analysis is importable; else walk EvalLog."""
    try:
        from inspect_ai.analysis import samples_df
    except ImportError:
        return _rows_from_eval_logs(logs)

    df = samples_df(logs)
    if hasattr(df, "to_dict"):
        records = df.to_dict(orient="records")
    else:
        records = list(df)
    return writer_rows_from_samples(records)


def _rows_from_eval_logs(logs: Any) -> list[dict]:
    """Fallback if samples_df is unavailable: read EvalLog.samples."""
    if not isinstance(logs, (list, tuple)):
        logs = [logs]
    rows: list[dict] = []
    for log in logs:
        for sample in getattr(log, "samples", None) or []:
            meta = getattr(sample, "metadata", None) or {}
            output = getattr(sample, "output", None)
            completion = ""
            if output is not None:
                completion = getattr(output, "completion", None) or str(output)
            rows.append({
                "id": getattr(sample, "id", None),
                "test_case_id": meta.get("test_case_id"),
                "epoch": getattr(sample, "epoch", 0),
                "output": completion,
                "error": getattr(sample, "error", None),
                "score": _score_value(getattr(sample, "scores", None)),
            })
    return writer_rows_from_samples(rows)


def _score_value(scores: Any) -> Any:
    if not scores:
        return None
    if isinstance(scores, dict):
        first = next(iter(scores.values()), None)
        return getattr(first, "value", first)
    return None
