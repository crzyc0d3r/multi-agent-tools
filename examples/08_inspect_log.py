"""Read the counterfactual log the router just wrote.

Door 1: every request records the candidate set, each score at that moment,
which filter eliminated each reject, the immutable fit_id, and the propensity.
None of that can be backfilled. This is what makes a later policy change
evaluable off existing traffic instead of a live A/B.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import dump, require_catalog
from switchboard import db


RECENT = """
SELECT rd.at, rd.request_id, rd.auto_mode, rd.task_type_id, rd.difficulty,
       rd.reason, rd.decide_ms, rd.propensity, rd.tie_broken_on,
       rd.policy_version, rd.fit_id,
       m.slug AS model, p.slug AS provider, e.lane::text AS lane,
       rd.candidates, rd.eliminated
FROM route_decision rd
JOIN endpoint e ON e.id = rd.chosen_endpoint_id
JOIN model m ON m.id = e.model_id
JOIN provider p ON p.id = e.provider_id
ORDER BY rd.at DESC
LIMIT 8
"""

CATALOG = """
SELECT
  (SELECT count(*) FROM endpoint WHERE enabled) AS endpoints,
  (SELECT count(*) FROM price WHERE effective_to IS NULL AND confirmed) AS confirmed_prices,
  (SELECT count(*) FROM price WHERE effective_to IS NULL AND NOT confirmed) AS unconfirmed_prices,
  (SELECT count(*) FROM route_decision) AS decisions,
  (SELECT count(*) FROM session_pin WHERE expires_at > now()) AS live_pins,
  (SELECT version FROM policy WHERE live) AS live_policy
"""


def main() -> None:
    require_catalog()
    summary = db.fetchone(CATALOG)
    print("== catalog + log ==")
    print(dump(summary))

    rows = db.fetchall(RECENT)
    if not rows:
        print("\nno route_decision rows yet. run 02_auto_modes.py first.")
        return

    print(f"\n== last {len(rows)} decisions ==")
    for row in rows:
        print(
            f"\n{row['at']}  {row['auto_mode']:14}  "
            f"{row['task_type_id']}/{row['difficulty']}  "
            f"{row['provider']}/{row['model']}  "
            f"reason={row['reason']}  {row['decide_ms']}ms"
        )
        print(f"  request    {row['request_id']}")
        print(f"  propensity {row['propensity']}  tie={row['tie_broken_on']}")
        candidates = row["candidates"] or []
        print(f"  candidates ({len(candidates)} kept for the log)")
        for cand in candidates[:5]:
            print(
                f"    {cand.get('provider')}/{cand.get('model'):<32}  "
                f"u={cand.get('utility')}  ${cand.get('usd')}  "
                f"{cand.get('source')}  priced={cand.get('priced')}"
            )
        eliminated = row["eliminated"] or []
        reasons: dict[str, int] = {}
        for item in eliminated:
            why = item.get("filter") or "?"
            reasons[why] = reasons.get(why, 0) + 1
        if reasons:
            print("  eliminated", "  ".join(f"{k}={v}" for k, v in sorted(reasons.items())))


if __name__ == "__main__":
    main()
