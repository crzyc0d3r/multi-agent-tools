"""Routing is a per-conversation decision.

Switching models on turn two throws away the prompt cache and re-pays full
input price. Send X-Session-Id and turn two comes back with reason=sticky.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import print_call, post_json, require_catalog


def main() -> None:
    require_catalog()
    session = str(uuid.uuid4())
    print(f"X-Session-Id  {session}")

    first = post_json(
        "/v1/chat/completions",
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "Summarize what a CTE is in SQL, briefly."}],
            "max_tokens": 128,
        },
        session_id=session,
    )
    print_call("turn 1 -- fresh decision", first)

    second = post_json(
        "/v1/chat/completions",
        {
            "model": "auto:cheap",
            "messages": [
                {"role": "user", "content": "Summarize what a CTE is in SQL, briefly."},
                {"role": "assistant", "content": "(previous answer)"},
                {"role": "user", "content": "Now write one using WITH."},
            ],
            "max_tokens": 128,
        },
        session_id=session,
    )
    print_call("turn 2 -- same session, different policy, should stay sticky", second)

    third = post_json(
        "/v1/chat/completions",
        {
            "model": "auto:cheap",
            "messages": [{"role": "user", "content": "Now write one using WITH."}],
            "max_tokens": 128,
        },
        session_id=str(uuid.uuid4()),
    )
    print_call("turn 2b -- new session, cheap policy is free to pick again", third)


if __name__ == "__main__":
    main()
