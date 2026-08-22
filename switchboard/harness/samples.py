"""Map inspect_ai samples_df() rows (or any dict-shaped sample) into writer rows.

Decision #1 picked inspect_ai for a documented row-per-attempt dataframe. The
writer still needs `test_case_id` -- without it the row is skipped and the
index never moves. This mapper is the join. It accepts a list of dicts so the
silent-failure cases can be unit-tested without inspect_ai or pandas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping


def _first(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _metadata(row: Mapping[str, Any]) -> dict:
    meta = row.get("metadata")
    if isinstance(meta, dict):
        return meta
    # inspect_ai analysis sometimes flattens metadata_* columns.
    out = {}
    for key, value in row.items():
        if key.startswith("metadata_") and value is not None:
            out[key[len("metadata_"):]] = value
    return out


def _content_from_output(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        choices = output.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            return msg.get("content") or ""
        if "completion" in output:
            return str(output.get("completion") or "")
        if "content" in output:
            return str(output.get("content") or "")
    return str(output)


def _as_openai_response(row: Mapping[str, Any], text: str) -> dict:
    existing = row.get("response")
    if isinstance(existing, dict) and (existing.get("choices") or existing.get("usage")):
        return existing
    output = row.get("output")
    if isinstance(output, dict) and output.get("choices"):
        return output
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    finish = _first(row, "stop_reason", "finish_reason") or "stop"
    return {
        "choices": [{"finish_reason": finish, "message": {"content": text}}],
        "usage": usage,
        "model": row.get("model"),
    }


def writer_row_from_sample(row: Mapping[str, Any], *,
                           default_case_id: int | None = None,
                           sample_idx: int | None = None) -> dict[str, Any]:
    """One samples_df-like record -> one write_samples() dict.

    Missing test_case_id is preserved as a missing key so the writer increments
    skipped_no_case rather than inventing a join.
    """
    meta = _metadata(row)
    case_id = _first(row, "test_case_id") or meta.get("test_case_id") or default_case_id
    # inspect_ai Sample.id is often the case id we set; only use it if numeric.
    if case_id is None:
        raw_id = _first(row, "id", "sample_id")
        if raw_id is not None and str(raw_id).isdigit():
            case_id = int(raw_id)

    text = _content_from_output(
        _first(row, "output", "completion", "answer") or ""
    )
    if not text:
        text = str(row.get("input") and "")  # never treat the prompt as the answer
        text = _content_from_output(row.get("messages")) or ""

    score = _first(row, "score", "score_headline")
    if isinstance(score, dict):
        score = score.get("value") or score.get("score")

    err = _first(row, "error")
    status = _first(row, "http_status", "status_code")
    out: dict[str, Any] = {
        "sample_idx": sample_idx if sample_idx is not None else int(
            _first(row, "sample_idx", "epoch", "repeat") or 0
        ),
        "response": _as_openai_response(row, text),
        "started_at": _first(row, "started_at") or datetime.now(timezone.utc),
        "latency_ms": _first(row, "latency_ms", "total_time"),
        "ttft_ms": _first(row, "ttft_ms"),
        "score": float(score) if score is not None and score != "" else None,
        "expects_schema": bool(meta.get("expects_schema") or row.get("expects_schema")),
        "schema_valid": meta.get("schema_valid", row.get("schema_valid")),
        "reasoning_text": _first(row, "reasoning_text"),
        "batch": bool(row.get("batch")),
    }
    if case_id is not None:
        out["test_case_id"] = int(case_id)
    if err:
        out["error"] = str(err)
    if status is not None:
        out["http_status"] = int(status)
    if row.get("error_body"):
        out["error_body"] = row["error_body"]
    if row.get("headers"):
        out["headers"] = row["headers"]
    return out


def writer_rows_from_samples(rows: Iterable[Mapping[str, Any]], *,
                             default_case_id: int | None = None) -> list[dict]:
    return [
        writer_row_from_sample(row, default_case_id=default_case_id, sample_idx=i)
        if "sample_idx" not in row and "epoch" not in row
        else writer_row_from_sample(row, default_case_id=default_case_id)
        for i, row in enumerate(rows)
    ]
