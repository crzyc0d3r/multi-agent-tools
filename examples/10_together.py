"""One walk through the whole stack, in order.

  1. health -- is the data plane up, live fit or static tier?
  2. catalog -- endpoints in Postgres (sync if empty)
  3. four auto modes on the same SQL prompt
  4. a couple of task shapes so the classifier has something to say
  5. the counterfactual log those requests just wrote
  6. harness pre-flight -- what a sweep would cost, no dispatch

Completions need provider keys in LiteLLM. The routing decision does not.
A 502 on the body after a populated x-switchboard-* header (or a new
route_decision row) is the expected first-day outcome.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples import _common as C
from examples._common import get_json, print_call, post_json, require_catalog, router_base


def step(n: int, title: str) -> None:
    print(f"\n{'=' * 72}\n{n}. {title}\n{'=' * 72}")


def chat(title: str, content: str, model: str = "auto", **extra) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 128,
    }
    body.update(extra)
    print_call(title, post_json("/v1/chat/completions", body))


def main() -> None:
    step(1, "health")
    print(f"router  {router_base()}")
    health = get_json("/health")
    print(C.dump(health))

    step(2, "catalog")
    n = require_catalog()
    print(f"{n} enabled endpoints")

    step(3, "same prompt, four policies")
    sql = "SELECT id, total FROM orders JOIN customers ON customers.id = orders.customer_id"
    for mode in ("auto", "auto:cheap", "auto:quality", "auto:fast"):
        chat(mode, sql, model=mode)

    step(4, "task shapes the lexical classifier can see")
    chat("code_gen", "Write a Python function that merges two sorted lists.")
    chat(
        "structured_extract",
        "hello",
        response_format={"type": "json_object"},
    )
    chat("fail-open general", "hello")

    step(5, "counterfactual log")
    from switchboard import db

    rows = db.fetchall(
        """
        SELECT rd.at, rd.auto_mode, rd.task_type_id, rd.difficulty, rd.reason,
               rd.decide_ms, m.slug AS model, p.slug AS provider
        FROM route_decision rd
        JOIN endpoint e ON e.id = rd.chosen_endpoint_id
        JOIN model m ON m.id = e.model_id
        JOIN provider p ON p.id = e.provider_id
        ORDER BY rd.at DESC
        LIMIT 8
        """
    )
    for row in rows:
        print(
            f"  {row['auto_mode']:14}  {row['task_type_id']}/{row['difficulty']}  "
            f"{row['provider']}/{row['model']}  {row['reason']}  {row['decide_ms']}ms"
        )
    print("more detail:  python examples/08_inspect_log.py")

    step(6, "harness pre-flight (no dispatch)")
    from switchboard.harness.preflight import (
        BudgetExceeded,
        KillSwitchEngaged,
        authorize,
        estimate,
    )
    from switchboard.harness.run import plan_sweep, preflight_report

    sweep = plan_sweep("smoke", k_samples=3, limit=8, fraction=0.05)
    print(C.dump(preflight_report(sweep)))
    try:
        authorize(estimate(sweep.plans))
    except KillSwitchEngaged as exc:
        print(f"kill switch engaged: {exc}")
        sys.exit(3)
    except BudgetExceeded as exc:
        print(f"budget exceeded: {exc}")
        sys.exit(4)
    print("authorize() passed. this walk does not dispatch.")
    print("first slice: python -m switchboard.harness.run --kind smoke --limit 2 --k 3 --dispatch")


if __name__ == "__main__":
    main()
