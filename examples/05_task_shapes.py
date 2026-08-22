"""The lexical classifier is local, zero tokens, and fails open to `general`.

These prompts are shaped like the patterns in `switchboard/router/classify.py`.
`x-switchboard-task` is `task_type/difficulty`. A request carrying
`response_format` is structured_extract regardless of wording; a `tools` array
is tool_loop the same way.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import print_call, post_json, require_catalog

CASES = [
    (
        "sql",
        "Write a SQL query that joins orders to customers and returns revenue by month.",
        {},
    ),
    (
        "code_gen",
        "Write a Python function that returns the nth Fibonacci number. Include a test.",
        {},
    ),
    (
        "code_review",
        "Review this function and find the bugs:\n\ndef add(a, b):\n    return a - b\n",
        {},
    ),
    (
        "structured_extract -- wording",
        "Extract the vendor, total, and due date from this invoice. Return only JSON.",
        {},
    ),
    (
        "structured_extract -- response_format beats wording",
        "hello there, just chatting",
        {"response_format": {"type": "json_object"}},
    ),
    (
        "tool_loop -- tools array beats wording",
        "What is the weather in Austin?",
        {
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }]
        },
    ),
    (
        "classify_route",
        "Classify this support ticket: which category is it? billing, outage, or how-to.",
        {},
    ),
    (
        "long_summarize",
        "Summarize the key points of the attached report in five bullets.",
        {},
    ),
    (
        "general -- fail open, not a guessed label",
        "hello",
        {},
    ),
]


def main() -> None:
    require_catalog()
    for title, content, extra in CASES:
        body = {
            "model": "auto",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 128,
        }
        body.update(extra)
        print_call(title, post_json("/v1/chat/completions", body))


if __name__ == "__main__":
    main()
