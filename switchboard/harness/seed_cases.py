"""A handful of frozen test_case rows so the writer has a join key.

The writer skips any sample without test_case_id -- that is the silent-failure
the first live slice has to close. Public benchmarks belong in `calibration`
and never drive routing; these are authored, frozen, and tiny.

Idempotent: unique on (prompt_sha, task_type_id). Safe to run twice.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from switchboard import db

# Keep this SMALL. A full suite is a later job; the writer just needs a join key
# for the first --limit 2 --k 3 slice.
SEED: tuple[dict[str, Any], ...] = (
    {
        "task_type_id": "code_gen",
        "difficulty": 1,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Write a Python function named add(a, b) that returns the sum of "
            "two integers. Reply with only the function, no markdown."}]},
        "grader": {"kind": "unit_tests", "entry": "add", "compile_only": True,
                   "tests": "def test_add():\n    assert add(2, 3) == 5\n"},
    },
    {
        "task_type_id": "code_gen",
        "difficulty": 2,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Write a Python function named is_even(n) that returns True if n "
            "is even, else False. Reply with only the function, no markdown."}]},
        "grader": {"kind": "unit_tests", "entry": "is_even", "compile_only": True,
                   "tests": "def test_even():\n    assert is_even(4) is True\n"},
    },
    {
        "task_type_id": "sql",
        "difficulty": 1,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Table customers(id INTEGER, name TEXT). Write a SQL query that "
            "returns every name. Reply with only the SQL."}]},
        "grader": {"kind": "sql", "ordered": False,
                   "setup": "CREATE TABLE customers(id INTEGER, name TEXT); "
                            "INSERT INTO customers VALUES (1, 'Ada'), (2, 'Bob');",
                   "golden": [["Ada"], ["Bob"]]},
    },
    {
        "task_type_id": "sql",
        "difficulty": 2,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Table nums(n INTEGER) holds 1, 2, 3. Write SQL that returns the "
            "sum of n as total. Reply with only the SQL."}]},
        "grader": {"kind": "sql", "ordered": False,
                   "setup": "CREATE TABLE nums(n INTEGER); "
                            "INSERT INTO nums VALUES (1), (2), (3);",
                   "golden": [[6]]},
    },
    {
        "task_type_id": "structured_extract",
        "difficulty": 1,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Extract JSON with keys name and year from: "
            "Ada Lovelace was born in 1815. Reply with only JSON."}]},
        "grader": {"kind": "json_schema",
                   "schema": {"required": ["name", "year"]},
                   "expected": {"name": "Ada Lovelace", "year": 1815}},
    },
    {
        "task_type_id": "structured_extract",
        "difficulty": 2,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Extract JSON with keys city and country from: "
            "The meeting is in Paris, France. Reply with only JSON."}]},
        "grader": {"kind": "json_schema",
                   "schema": {"required": ["city", "country"]},
                   "expected": {"city": "Paris", "country": "France"}},
    },
    {
        "task_type_id": "classify_route",
        "difficulty": 1,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Classify this request as one of: sql, code_gen, general. "
            "Reply with only the label.\n\nWrite a SELECT that lists users."}]},
        "grader": {"kind": "exact_label", "label": "sql",
                   "allowed": ["sql", "code_gen", "general"]},
    },
    {
        "task_type_id": "classify_route",
        "difficulty": 1,
        "source": "authored",
        "prompt": {"messages": [{"role": "user", "content":
            "Classify this request as one of: sql, code_gen, general. "
            "Reply with only the label.\n\nWrite a Python function that reverses a string."}]},
        "grader": {"kind": "exact_label", "label": "code_gen",
                   "allowed": ["sql", "code_gen", "general"]},
    },
)


def prompt_sha(prompt: dict) -> str:
    blob = json.dumps(prompt, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def seed_definitions() -> list[dict[str, Any]]:
    """Pure: the rows we would insert, with hashes. No DB."""
    out = []
    for case in SEED:
        prompt = case["prompt"]
        out.append({
            **case,
            "split": "frozen",
            "private": False,
            "prompt_sha": prompt_sha(prompt),
        })
    return out


UPSERT = """
INSERT INTO test_case
  (task_type_id, split, difficulty, prompt, grader, private, prompt_sha, source)
VALUES
  (%(task_type_id)s, %(split)s, %(difficulty)s, %(prompt)s, %(grader)s,
   %(private)s, %(prompt_sha)s, %(source)s)
ON CONFLICT (prompt_sha, task_type_id) DO NOTHING
"""


def seed() -> dict:
    """Insert the handful. Returns how many were new vs already present."""
    defs = seed_definitions()
    before = db.fetchone("SELECT count(*) AS n FROM test_case WHERE source = 'authored'")
    for case in defs:
        db.execute(UPSERT, {
            "task_type_id": case["task_type_id"],
            "split": case["split"],
            "difficulty": case["difficulty"],
            "prompt": json.dumps(case["prompt"]),
            "grader": json.dumps(case["grader"]),
            "private": case["private"],
            "prompt_sha": case["prompt_sha"],
            "source": case["source"],
        })
    after = db.fetchone("SELECT count(*) AS n FROM test_case WHERE source = 'authored'")
    n_after = int(after["n"]) if after else 0
    n_before = int(before["n"]) if before else 0
    return {"authored_before": n_before, "authored_after": n_after,
            "definitions": len(defs)}


def load_cases(task_types: tuple[str, ...] | None = None) -> list[dict]:
    sql = """
    SELECT id, task_type_id, difficulty, prompt, grader, prompt_sha, split
    FROM test_case
    WHERE split = 'frozen'
    """
    params: tuple = ()
    if task_types:
        sql += " AND task_type_id = ANY(%s)"
        params = (list(task_types),)
    sql += " ORDER BY id"
    return db.fetchall(sql, params or None)


def main() -> int:
    from pprint import pprint

    pprint(seed())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
