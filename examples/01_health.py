"""Is the data plane up, and is it routing off a live fit or the static tier table?

An empty index is not unhealthy. The static tier table is the primary path;
the index only overrides a cell once n_scored clears policy.min_n.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._common import dump, get_json, router_base


def main() -> None:
    print(f"router  {router_base()}")
    health = get_json("/health")
    print(dump(health))
    if health.get("index") == "static_tier_only":
        print("\nno live fit yet -- every request scores off static_tier. that is expected.")
    print(f"\n{health.get('endpoints', 0)} endpoints in the in-memory view")

    listing = get_json("/v1/models")
    autos = [m for m in listing["data"] if (m.get("switchboard") or {}).get("auto")]
    endpoints = [m for m in listing["data"] if not (m.get("switchboard") or {}).get("auto")]
    print(f"{len(autos)} routing directives, {len(endpoints)} concrete endpoints")
    print("directives:", ", ".join(m["id"] for m in autos))
    if endpoints:
        print("sample endpoints:")
        for model in endpoints[:8]:
            sb = model.get("switchboard") or {}
            print(f"  {model['id']:40}  {sb.get('lane')}  "
                  f"reachable_on={list(sb.get('reachable_on') or ())}")


if __name__ == "__main__":
    main()
