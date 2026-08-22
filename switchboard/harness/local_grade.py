"""Grade a first-slice response with the existing graders, no live sandbox host.

code_gen: compile-only (ast.parse + symbol check). Executing model-authored
code on the machine that holds provider keys is exactly the posture the
harness image exists to avoid. A compile check is not a unit-test pass.

sql: SELECT-only against an in-memory sqlite built from the seed `setup`.
Anything that is not a SELECT is refused as a harness_error rather than exec'd.

structured_extract / classify_route: the existing graders, unchanged.
"""

from __future__ import annotations

import ast
import re
import sqlite3
from typing import Any

from switchboard.harness.graders import (
    Grade,
    grade_exact_label,
    grade_json_schema,
    grade_sql,
    grade_unit_tests,
)


_FENCE = re.compile(r"^\s*```(?:python|sql|json)?\s*(.*?)\s*```\s*$", re.S)
_SELECT_ONLY = re.compile(r"^\s*select\b", re.I)


def _strip(text: str) -> str:
    m = _FENCE.match(text or "")
    return (m.group(1) if m else (text or "")).strip()


def _text_from_response(response: dict) -> str:
    choices = response.get("choices") or []
    if choices:
        return (choices[0].get("message") or {}).get("content") or ""
    blocks = response.get("content") or []
    return "".join(b.get("text", "") for b in blocks if isinstance(b, dict))


def grade_case(task_type: str, grader: dict, response: dict) -> Grade:
    text = _strip(_text_from_response(response))
    kind = (grader.get("kind") or "")

    if task_type == "classify_route" or kind == "exact_label":
        return grade_exact_label(text, grader["label"], grader.get("allowed") or [grader["label"]])

    if task_type == "structured_extract" or kind == "json_schema":
        return grade_json_schema(text, grader.get("schema") or {}, expected=grader.get("expected"))

    if task_type == "sql" or kind == "sql":
        return _grade_sql_select(text, grader)

    if task_type == "code_gen" or kind == "unit_tests":
        if grader.get("compile_only"):
            return _grade_compile_only(text, grader.get("entry") or "")
        # Without a sandbox runner we must not invent a pass. The existing
        # grader treats a missing runner as infrastructure.
        return grade_unit_tests({"infrastructure_error": "sandbox not wired for first slice"})

    return Grade(0.0, False, f"no first-slice grader for {task_type}/{kind}", grader_failed=True)


def _grade_compile_only(text: str, entry: str) -> Grade:
    if not text:
        return Grade(0.0, False, "empty code")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return Grade(0.0, False, f"syntax error: {exc}")
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if entry and entry not in names:
        return Grade(0.0, False, f"missing function {entry!r}, found {sorted(names)}")
    return Grade(1.0, True, f"compiled; {entry} present")


def _grade_sql_select(text: str, grader: dict) -> Grade:
    sql = text.rstrip().rstrip(";")
    if not sql:
        return Grade(0.0, False, "empty SQL")
    if not _SELECT_ONLY.match(sql) or re.search(r"\b(insert|update|delete|drop|alter|attach|pragma)\b", sql, re.I):
        return Grade(0.0, False, "refusing to execute non-SELECT SQL")
    conn = sqlite3.connect(":memory:")
    try:
        if grader.get("setup"):
            conn.executescript(grader["setup"])
        try:
            cur = conn.execute(sql)
            rows = [list(r) for r in cur.fetchall()]
        except sqlite3.Error as exc:
            return grade_sql(None, grader.get("golden") or [], error=str(exc))
        return grade_sql(rows, grader.get("golden") or [], ordered=bool(grader.get("ordered")))
    finally:
        conn.close()
