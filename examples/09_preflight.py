"""Plan a sweep and print what it would cost -- without calling a provider.

The expensive mistakes all happen between deciding to run a sweep and finding
out what it cost. `plan_sweep` + `preflight_report` + `authorize` are the
control-plane half that is actually built. `--dispatch` is accepted and then
refused on purpose.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import require_catalog
from switchboard.harness.run import plan_sweep, preflight_report
from switchboard.harness.preflight import BudgetExceeded, KillSwitchEngaged, authorize, estimate


def main() -> None:
    require_catalog()
    # A tiny slice so this is a demo, not a 124k-call estimate. Drop --limit
    # (here: limit=8) to see the real smoke grid.
    sweep = plan_sweep("smoke", k_samples=3, limit=8, fraction=0.05)
    report = preflight_report(sweep)
    print(json.dumps(report, indent=2))

    try:
        authorize(estimate(sweep.plans))
    except KillSwitchEngaged as exc:
        print(f"\nkill switch engaged: {exc}")
        sys.exit(3)
    except BudgetExceeded as exc:
        print(f"\nbudget exceeded: {exc}")
        sys.exit(4)

    print("\nauthorize() passed. this sample does not dispatch.")
    print("first live slice (needs keys + registered LiteLLM models):")
    print("  python -m switchboard.harness.run --kind smoke --limit 2 --k 3 --dispatch")
    print("same report, whole catalog, from the harness image:")
    print("  docker compose --profile control run --rm harness")


if __name__ == "__main__":
    main()
