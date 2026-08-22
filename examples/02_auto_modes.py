"""Same prompt, four policies. `model` is a weight vector, not a model id.

On a cold index the static tier table still separates cheap / quality / fast
because those modes change the z-score weights. After a sweep, a measured cell
overrides the tier guess where n_scored >= 30.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import print_call, post_json, require_catalog

PROMPT = (
    "SELECT name, email FROM users JOIN orders ON orders.user_id = users.id "
    "WHERE orders.created_at > '2026-01-01'"
)


def main() -> None:
    require_catalog()
    for mode in ("auto", "auto:cheap", "auto:quality", "auto:fast"):
        call = post_json(
            "/v1/chat/completions",
            {
                "model": mode,
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 256,
            },
        )
        print_call(mode, call)
    print(
        "\ncompare x-switchboard-model across the four calls. "
        "a 502 on the body is fine -- the decision already happened."
    )


if __name__ == "__main__":
    main()
