"""The scheduler. Tiered cadence, plus the jobs that must never be missed.

  daily      partition roll-forward, catalog sync, smoke on ~5% of the grid
  weekly     full sweep
  on-discovery  deep suite when the catalog turns up a model we have never seen

The partition roll is first for a reason: Postgres creates no partitions
automatically and an insert with no matching partition is a HARD ERROR. A missed
roll does not degrade the system, it stops every write to `attempt`,
`route_decision`, `prod_outcome` and `probe_result` at once.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from switchboard import db

log = logging.getLogger("switchboard.scheduler")

DAY = 86_400.0


@dataclass
class Job:
    name: str
    interval_s: float
    fn: Callable[[], dict]
    # Jobs that must run even if the previous tick failed. A missed partition roll
    # takes down every write path in the system, so it is never skipped.
    critical: bool = False
    last_run: float = 0.0


def roll_partitions() -> dict:
    """Three months ahead, every day. Running it twice is a no-op.

    The margin is deliberately far larger than the cadence: the failure mode is
    total write loss, and three months of slack means a scheduler outage has to
    last a quarter before it bites.
    """
    rows = db.fetchall("SELECT * FROM roll_partitions(3)")
    return {"partitions_ensured": len(rows)}


def sync_catalog() -> dict:
    from switchboard.catalog.sync import sync

    return sync()


def prune_sessions() -> dict:
    db.execute("DELETE FROM session_pin WHERE expires_at < now() - interval '1 day'")
    return {"pruned": True}


def discover_new_models() -> dict:
    """Anthropic's dateless ids are pinned snapshots that will NEVER silently
    upgrade, so a new model only appears if we poll for it. Everything first seen
    in the last day is a deep-suite candidate."""
    rows = db.fetchall(
        """SELECT e.id, m.slug, p.slug AS provider
           FROM endpoint e JOIN model m ON m.id = e.model_id
           JOIN provider p ON p.id = e.provider_id
           WHERE e.first_seen_at > now() - interval '1 day'
           ORDER BY e.id"""
    )
    ids = [r["id"] for r in rows[:50]]
    out = {"new_endpoints": len(rows), "ids": ids}
    if ids:
        from switchboard.probes.compat import run as run_compat

        try:
            out["compat"] = run_compat(endpoint_ids=ids, limit=min(len(ids), 20))
        except Exception as exc:  # noqa: BLE001
            log.exception("compat probe on discovery failed")
            out["compat"] = {"error": str(exc)}
    return out


def check_t0_coverage() -> dict:
    """Door 4 enforcement: warn, then actually send a limited T0 slice.

    An endpoint routed before its baseline exists permanently forfeits the
    ability to say how fast it has drifted since -- the origin cannot be
    reconstructed from traffic a since-changed policy was already routing.
    """
    import os

    from switchboard.probes.probe_set import endpoints_missing_t0
    from switchboard.probes.runner import ProbeRefused, run_t0

    missing = endpoints_missing_t0()
    out: dict = {"missing_t0": len(missing)}
    if not missing:
        return out
    log.warning(
        "%d enabled endpoints have no T0 baseline; sending a limited T0 slice.",
        len(missing),
    )
    limit = int(os.environ.get("T0_PROBE_LIMIT", "2"))
    try:
        out["t0_run"] = run_t0(limit=limit)
    except ProbeRefused as exc:
        log.error("T0 runner refused: %s", exc)
        out["t0_run"] = {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        log.exception("T0 runner failed")
        out["t0_run"] = {"error": str(exc)}
    out["missing_t0_after"] = len(endpoints_missing_t0())
    return out


def check_price_freshness() -> dict:
    """Prices are the clock that fails SILENTLY -- a stale one can invert a cost
    ranking with no error anywhere. Expiries are surfaced before they land."""
    expiring = db.fetchall(
        """SELECT p.id, m.slug, p.expires_at
           FROM price p JOIN endpoint e ON e.id = p.endpoint_id
           JOIN model m ON m.id = e.model_id
           WHERE p.effective_to IS NULL AND p.expires_at IS NOT NULL
             AND p.expires_at < current_date + 30"""
    )
    unconfirmed = db.fetchone(
        "SELECT count(*) AS n FROM price WHERE effective_to IS NULL AND NOT confirmed"
    )["n"]
    stale = db.fetchone(
        """SELECT count(*) AS n FROM endpoint e
           WHERE e.enabled AND NOT EXISTS (
             SELECT 1 FROM price p WHERE p.endpoint_id = e.id
               AND p.effective_to IS NULL AND p.confirmed)"""
    )["n"]
    for row in expiring:
        log.warning("price for %s expires %s", row["slug"], row["expires_at"])
    return {"expiring_within_30d": len(expiring),
            "awaiting_second_source": unconfirmed,
            "endpoints_with_no_confirmed_price": stale}


def rebuild_index() -> dict:
    from switchboard.fit.build import build

    return build(go_live=True)


def probe_compat() -> dict:
    """Scheduled surface check. Hard --limit so this is not a 658-endpoint POST storm."""
    import os

    from switchboard.probes.compat import run as run_compat

    limit = int(os.environ.get("COMPAT_PROBE_LIMIT", "8"))
    return run_compat(limit=limit)


JOBS = [
    Job("roll_partitions", DAY, roll_partitions, critical=True),
    Job("sync_catalog", 6 * 3600, sync_catalog),
    Job("check_price_freshness", DAY, check_price_freshness),
    Job("discover_new_models", DAY, discover_new_models),
    Job("check_t0_coverage", DAY, check_t0_coverage),
    Job("probe_compat", DAY, probe_compat),
    Job("prune_sessions", DAY, prune_sessions),
    Job("rebuild_index", 7 * DAY, rebuild_index),
]


def run_once(jobs=JOBS, now: float | None = None) -> dict:
    now = now or time.time()
    results = {}
    for job in jobs:
        if now - job.last_run < job.interval_s:
            continue
        try:
            results[job.name] = job.fn()
            job.last_run = now
        except Exception as exc:  # noqa: BLE001
            # One failing job must not stop the others -- particularly not the
            # partition roll, which everything else depends on.
            log.exception("job %s failed", job.name)
            results[job.name] = {"error": str(exc)}
            if job.critical:
                raise
    return results


def main(tick_s: float = 300.0) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info("scheduler up; %d jobs", len(JOBS))
    # Roll partitions immediately on boot rather than waiting for the first tick:
    # a container restarted after a long outage must not take writes before the
    # current month's partition exists.
    roll_partitions()
    while True:
        try:
            out = run_once()
            if out:
                log.info("ran: %s", ", ".join(out))
        except Exception:  # noqa: BLE001
            log.exception("scheduler tick failed")
        time.sleep(tick_s)


if __name__ == "__main__":
    main()
