"""Build an immutable, versioned fit from raw attempts.

The index is DERIVED. If this table were dropped, nothing is lost but compute --
which is exactly the property that makes Door 2 (keep raw attempts) worth paying
for, and what lets the aggregation formula change without re-running the sweep.

A fit only goes live if the run that produced it met quorum: publishing a fit
from a 60%-complete sweep produces an index reflecting whichever providers
happened to be up, and that bias is indistinguishable from a quality finding.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone

from switchboard import db
from switchboard.fit.irt import family_prior, fit_cell, leave_one_out_prior, paired_delta

# Only model-attributable, actually-scored attempts move quality. Infrastructure
# failures are counted SEPARATELY and never as a bad answer.
SCORED_SQL = """
SELECT a.endpoint_id, t.task_type_id, t.difficulty, a.test_case_id,
       a.score, a.latency_ms, a.ttft_ms, a.usd_cost,
       f.id AS family_id
FROM attempt a
JOIN test_case t   ON t.id = a.test_case_id
JOIN endpoint e    ON e.id = a.endpoint_id
JOIN model m       ON m.id = e.model_id
JOIN model_family f ON f.id = m.family_id
WHERE a.outcome = 'scored'
  AND a.score IS NOT NULL
  AND a.started_at <= %s
  -- The calibration split is public benchmarks. It sanity-checks the harness and
  -- must NEVER drive routing, so it is excluded from the fit outright.
  AND t.split <> 'calibration'
"""

INFRA_SQL = """
SELECT a.endpoint_id, t.task_type_id, t.difficulty, count(*) AS n
FROM attempt a JOIN test_case t ON t.id = a.test_case_id
WHERE a.outcome IN ('rate_limited','provider_error','timeout')
  AND a.started_at <= %s
GROUP BY 1,2,3
"""

QUALITY_SIGNALS_SQL = """
SELECT a.endpoint_id, t.task_type_id, t.difficulty,
       avg((a.outcome = 'refused')::int)       AS refusal_rate,
       avg((a.outcome <> 'schema_invalid')::int) AS schema_ok_rate,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY a.latency_ms) AS p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY a.latency_ms) AS p95,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY a.ttft_ms) AS p50_ttft,
       avg(a.usd_cost) AS usd_per_case
FROM attempt a JOIN test_case t ON t.id = a.test_case_id
-- Model-attributable outcomes only: a 429 must not drag down a refusal rate.
WHERE a.outcome IN ('scored','refused','schema_invalid','degraded')
  AND a.started_at <= %s
GROUP BY 1,2,3
"""


def build(*, through: datetime | None = None, bootstrap_rounds: int = 1_000,
          go_live: bool = False, quorum: bool = True) -> dict:
    through = through or datetime.now(timezone.utc)

    rows = db.fetchall(SCORED_SQL, (through,))
    if not rows:
        return {"fit_id": None, "cells": 0, "note": "no scored attempts yet"}

    # cell -> item -> [scores]. The item grouping is what makes the bootstrap
    # resample items rather than attempts.
    by_cell: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    family_of: dict[int, int] = {}
    for r in rows:
        key = (r["endpoint_id"], r["task_type_id"], r["difficulty"])
        by_cell[key][r["test_case_id"]].append(float(r["score"]))
        family_of[r["endpoint_id"]] = r["family_id"]

    infra = {(r["endpoint_id"], r["task_type_id"], r["difficulty"]): r["n"]
             for r in db.fetchall(INFRA_SQL, (through,))}
    signals = {(r["endpoint_id"], r["task_type_id"], r["difficulty"]): r
               for r in db.fetchall(QUALITY_SIGNALS_SQL, (through,))}

    fit_id = db.fetchone(
        """INSERT INTO fit (n_attempts, attempts_through, params, live)
           VALUES (%s, %s, %s, false) RETURNING id::text AS id""",
        (len(rows), through, json.dumps({"bootstrap_rounds": bootstrap_rounds})),
    )["id"]

    # Priors are pooled from the RAW observed means. Shrinking toward a prior
    # that was itself already shrunk would compound the pull toward the mean on
    # every rebuild.
    #
    # The hierarchy is family -> task-wide -> global, and each cell's family prior
    # EXCLUDES that cell. Without the exclusion, a model alone in its family
    # shrinks toward its own mean, which does nothing -- and that is exactly the
    # case (a new model, few observations) where the winner's curse is worst.
    cell_mean: dict[tuple, tuple[float, int]] = {}
    pooled: dict[tuple, list[tuple[float, int]]] = defaultdict(list)
    task_pool: dict[tuple, list[tuple[float, int]]] = defaultdict(list)
    order: dict[tuple, list[tuple]] = defaultdict(list)
    for key, items in by_cell.items():
        endpoint_id, task, difficulty = key
        flat = [s for v in items.values() for s in v]
        stat = (sum(flat) / len(flat), len(items))
        cell_mean[key] = stat
        fam_key = (family_of[endpoint_id], task, difficulty)
        order[fam_key].append(key)
        pooled[fam_key].append(stat)
        task_pool[(task, difficulty)].append(stat)

    # The backstop: what the whole fleet does on this task at this difficulty.
    backstop = {k: family_prior(v)[0] for k, v in task_pool.items()}

    for (family_id, task, difficulty), members in pooled.items():
        mean, n = family_prior(members)
        db.execute(
            """INSERT INTO shrinkage_prior (fit_id, family_id, task_type_id,
                                            difficulty, prior_mean, prior_n)
               VALUES (%s,%s,%s,%s,%s,%s)""",
            (fit_id, family_id, task, difficulty, mean, n),
        )

    n_cells = 0
    for (endpoint_id, task, difficulty), items in by_cell.items():
        key = (endpoint_id, task, difficulty)
        fam_key = (family_of[endpoint_id], task, difficulty)
        idx = order[fam_key].index(key)
        prior_mean, prior_n = leave_one_out_prior(
            pooled[fam_key], idx, backstop.get((task, difficulty), 0.5)
        )
        cf = fit_cell(items, prior_mean, prior_n, bootstrap_rounds=bootstrap_rounds)
        sig = signals.get((endpoint_id, task, difficulty), {})

        db.execute(
            """INSERT INTO index_cell
                 (fit_id, endpoint_id, task_type_id, difficulty, n_scored,
                  n_infra_fail, quality_raw, quality, quality_lo, quality_hi,
                  p50_latency_ms, p95_latency_ms, p50_ttft_ms, usd_per_case,
                  refusal_rate, schema_ok_rate)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (fit_id, endpoint_id, task, difficulty, cf.n_scored,
             infra.get((endpoint_id, task, difficulty), 0),
             cf.quality_raw, cf.quality, cf.quality_lo, cf.quality_hi,
             _int(sig.get("p50")), _int(sig.get("p95")), _int(sig.get("p50_ttft")),
             sig.get("usd_per_case"),
             sig.get("refusal_rate"), sig.get("schema_ok_rate")),
        )
        n_cells += 1

    n_pairs = _write_paired_deltas(fit_id, by_cell, bootstrap_rounds)

    if go_live:
        if quorum:
            db.execute("UPDATE fit SET live = false WHERE live")
            db.execute("UPDATE fit SET live = true WHERE id = %s", (fit_id,))
        else:
            return {"fit_id": fit_id, "cells": n_cells, "paired_deltas": n_pairs,
                    "live": False, "note": "quorum not met; fit built but NOT published"}

    return {"fit_id": fit_id, "cells": n_cells, "paired_deltas": n_pairs, "live": go_live}


def _write_paired_deltas(fit_id: str, by_cell, bootstrap_rounds: int) -> int:
    """Paired deltas on identical items, each with its own interval.

    Computed here rather than at request time because it is O(endpoints^2) per
    cell -- which belongs squarely in the control plane, not in a 25ms budget.
    """
    grouped: dict[tuple, list[tuple[int, dict]]] = defaultdict(list)
    for (endpoint_id, task, difficulty), items in by_cell.items():
        grouped[(task, difficulty)].append((endpoint_id, items))

    n = 0
    for (task, difficulty), members in grouped.items():
        members.sort()
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a_id, a_items = members[i]
                b_id, b_items = members[j]
                delta, lo, hi, common = paired_delta(
                    a_items, b_items, rounds=min(bootstrap_rounds, 400)
                )
                if common < 2:
                    continue
                db.execute(
                    """INSERT INTO paired_delta
                         (fit_id, endpoint_a, endpoint_b, task_type_id, difficulty,
                          n_common, delta, delta_lo, delta_hi, tie)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT DO NOTHING""",
                    (fit_id, a_id, b_id, task, difficulty, common, delta, lo, hi,
                     lo <= 0.0 <= hi),
                )
                n += 1
    return n


def _int(v) -> int | None:
    return None if v is None else int(v)


if __name__ == "__main__":
    from pprint import pprint

    pprint(build(go_live=True))
