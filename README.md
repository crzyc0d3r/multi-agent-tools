# Switchboard

A self-hosted router that measures what models are actually good at, keeps that
in a live index, and sends each request to the model most likely to answer it
well at the lowest cost that clears the quality bar.

One Compose stack, two planes. The **control plane** runs on a schedule and
produces evidence. The **data plane** reads the resulting index and serves
traffic. They never share a latency budget: the router *reads* a precomputed
index and never evaluates anything live. There is no model call on the hot path.

Implements [`routing-plan.html`](routing-plan.html). Read
[`DECISIONS.md`](DECISIONS.md) for the choices this build made and the places
live data contradicted the plan.

## Contents

- [Status](#status)
- [How it is put together](#how-it-is-put-together)
- [Prerequisites](#prerequisites)
- [Quickstart](#quickstart)
- [Examples](#examples)
- [Talking to the router](#talking-to-the-router)
- [How a request is routed](#how-a-request-is-routed)
- [Catalog](#catalog)
- [Control plane](#control-plane)
- [Configuration](#configuration)
- [Compose services](#compose-services)
- [Schema and migrations](#schema-and-migrations)
- [Testing](#testing)
- [Repository layout](#repository-layout)
- [Design doors](#design-doors)
- [Implemented, not yet exercised live](#implemented-not-yet-exercised-live)

## Status

| Phase | State |
|---|---|
| **P0** skeleton and catalog | **built and running** |
| **P2** index and router | **built and running** |
| **P1** evidence | **built; not yet exercised live.** Plan, pre-flight, caps, kill switch, graders, outcome attribution, the `samples_df()` to `attempt` writer, the fit pipeline, first-slice `dispatch()`, LiteLLM register, seed cases, catalog verify, the T0 runner, the compat-probe writer, and smokes are in the tree and unit-tested. Provider keys in `.env` are still empty, so there are no real `attempt` rows and **no cell reflects a real model's quality**. |
| **P3** proof and feedback | schema and harvest path only |
| **P4** cascade and learned routing | cascade implemented and tested; the learned router needs 1,000-2,000 scored rows per domain that do not exist yet |
| **P5** optional surfaces | not built |

P3-P5 are gated on production traffic and a completed sweep, not on effort.

The first-slice paths exist. They have not been run against a provider. See
[Implemented, not yet exercised live](#implemented-not-yet-exercised-live).

With an empty index the router still routes correctly off the hand-written static
tier table. That is the primary path. The index only *overrides* a cell once
`n_scored` clears the policy `min_n` gate (30). An empty index is not unhealthy.

## How it is put together

```
                         callers
                            |
              +-------------v--------------+
              |  router :4000  DATA PLANE  |
              |  classify, filter, score   |
              |  read-only index in memory |
              +------+------------+--------+
                     |            |
                     |            +--> Postgres (switchboard)
                     |                 catalog, index, route_decision
                     v
              +------+---------------------+
              |  LiteLLM transport :4001   |
              |  normalize, retry, spend   |
              +------+---------------------+
                     |
                     v
                 providers

  CONTROL PLANE (profile: control, no published ports)
    harness     plan -> pre-flight -> dispatch (first slice; live sweep unrun)
    scheduler   partitions, catalog, freshness, weekly fit
```

Proxy is the interface. Docker is the packaging. The adapter lives inside the
router, in front of LiteLLM. Putting LiteLLM *downstream* means the router
proxies an already-OpenAI-shaped stream and never writes a provider stream state
machine.

LiteLLM gets its **own database** in the same Postgres instance. Its Prisma
migration owns whatever schema it is pointed at; pointed at Switchboard it
dropped every table and replaced them with `LiteLLM_*` tables. Observed, not
theorised. Spend logs stay joinable; Prisma cannot reach a Switchboard table.

## Prerequisites

- Docker Compose
- Python 3.13 (host-side catalog sync, tests, and the harness CLI)
- Provider keys only if you want to *dispatch*. Catalog sync of OpenRouter and
  Vercel needs none.

Every image tag is resolved and pinned, verified 2026-08-21:

| Image | Tag | Why that tag |
|---|---|---|
| `pgvector/pgvector` | `0.8.6-pg18` | exists on Docker Hub |
| `ghcr.io/berriai/litellm-database` | `v1.97.0` | latest stable as of 2026-08-16; never `main-stable` (removal target 2026-09-01), never `:latest` |
| `redis` | `7.4-alpine` | only under the `scale` profile |

Postgres 18 must mount data at `/var/lib/postgresql`, not `/var/lib/postgresql/data`.
The old path makes the container refuse to start.

## Quickstart

```bash
cp .env.example .env
```

Fill the four values that cannot be empty. `LITELLM_SALT_KEY` **cannot be
rotated** once the stack registers its first model (Door 3): change it and every
stored provider credential decrypts to garbage.

```bash
python -c "import secrets; print('POSTGRES_PASSWORD=' + secrets.token_urlsafe(24))"
python -c "import secrets; print('LITELLM_SALT_KEY=' + secrets.token_urlsafe(48))"
python -c "import secrets; print('LITELLM_MASTER_KEY=sk-' + secrets.token_urlsafe(32))"
python -c "import secrets; print('LITELLM_EVAL_KEY=sk-' + secrets.token_urlsafe(32))"
```

`LITELLM_EVAL_KEY` must be a *different* virtual key from production. Eval and
prod traffic share the same org-level rate limit; without the split, the harness
DoSes the router.

Bring up the data plane:

```bash
docker compose up -d db migrate transport router
```

Postgres publishes on `${POSTGRES_PORT:-5439}` because 5432 and 5433 were already
claimed on the machine this was built on. A squatting listener answers first with
"role does not exist" rather than a connection refusal.

Populate the catalog. OpenRouter and Vercel are unauthenticated:

```bash
export SWITCHBOARD_DSN=postgresql://switchboard:<password>@localhost:5439/switchboard
pip install -r requirements-router.txt
python -m switchboard.catalog.sync
```

The default DSN in `switchboard/config.py` points at port 5433. If you run sync
(or anything else) on the host, set `SWITCHBOARD_DSN` to the Compose port.

Or run it inside the harness image, which already has the DSN and the vendored
registry:

```bash
docker compose --profile control run --rm harness python -m switchboard.catalog.sync
```

Point any OpenAI client at the router. `model` is the routing directive:

```bash
curl -s localhost:4000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"hello"}]}'
```

The decision is made before the upstream call. Response headers report the model
chosen, the fit version, and the reason. Completions themselves need provider
keys registered with LiteLLM; the routing decision and the headers do not.

Health, including whether the router is on a live fit or the static tier table:

```bash
curl -s localhost:4000/health
```

## Examples

[`examples/`](examples/README.md) is a walk through using the pieces together.
`00` runs the same `route()` the server uses, offline. `10` is the live
walkthrough: health, catalog, four auto modes, task shapes, the
`route_decision` log, and a harness pre-flight that refuses to pretend it
dispatched.

```bash
python examples/00_offline_route.py
python examples/10_together.py
```

First live slice (needs Compose up, catalog synced, LiteLLM models registered, and
at least one provider key). Does not move the index:

```bash
python -m switchboard.harness.seed_cases
python -m switchboard.catalog.litellm_register --limit 8
python -m switchboard.harness.run --kind smoke --limit 2 --k 3 --dispatch
```

See `examples/README.md` for the rest of the close-out commands. Provider keys
were empty when this path was wired; a successful `--dispatch` that writes
`attempt` rows is still outstanding.

## Talking to the router

Two endpoints, one per wire format (Option A -- see DECISIONS.md, lane contract):

| Endpoint | Wire | Lanes reachable |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI | Lane A only (normalized) |
| `POST /v1/messages` | Anthropic | Lane A and Lane B (passthrough) |
| `GET /v1/models` | OpenAI list, plus additive capability fields | |
| `GET /health` | liveness plus index state | |
| `GET /` | 204 | |

A caller on `/v1/chat/completions` can never be handed Lane B bytes. `lane` is a
feasibility constraint in the hard filter, not a preference. `/v1/models`
reports `reachable_on` per endpoint so a client does not have to discover this
by failing.

### Routing directives

`model` is not "which model to call". It is which policy to apply:

| Value | Quality | Cost | Latency | Risk |
|---|---:|---:|---:|---:|
| `auto` | 1.00 | 0.55 | 0.20 | 0.60 |
| `auto:cheap` | 0.60 | 1.30 | 0.20 | 0.60 |
| `auto:quality` | 1.60 | 0.15 | 0.10 | 0.80 |
| `auto:fast` | 0.80 | 0.30 | 1.40 | 0.60 |
| an explicit model id | bypass every stage; unknown id is a 400, not a silent substitution | | | |

Weights live in `policy` (seeded in `db/migrations/009_seed.sql`). Scoring uses
z-scores, so the four numbers are comparable. A raw weighted sum on native units
lets cost dominate everything.

### Per-request knobs

Namespaced under `switchboard` so they cannot collide with a future OpenAI field:

```json
{
  "model": "auto:cheap",
  "messages": [{"role": "user", "content": "..."}],
  "switchboard": {
    "max_usd": 0.02,
    "zdr": true,
    "allowed_providers": ["openrouter", "groq"],
    "quality_floor": 0.8,
    "latency_budget_ms": 1500
  }
}
```

`max_usd` is a ceiling, not a preference. An unpriced endpoint can never satisfy
it: the caller asked for a guarantee the router is not in a position to give.

### Session stickiness

Routing is a per-*conversation* decision. Switching models on turn two throws
away the prompt cache and re-pays full input price.

Send `X-Session-Id` on subsequent turns. Anything that is not already a UUID is
hashed to one; a missing header starts a new session. Pins last
`policy.session_ttl_s` (default 1800s) in `session_pin`.

### Response headers

| Header | Meaning |
|---|---|
| `x-switchboard-model` | model slug actually chosen |
| `x-switchboard-endpoint-id` | routing unit id |
| `x-switchboard-provider` | provider slug |
| `x-switchboard-lane` | `normalized` or `passthrough` |
| `x-switchboard-reason` | `explicit`, `sticky`, `index`, `static_tier`, or `cascade` |
| `x-switchboard-policy` | policy version |
| `x-switchboard-fit` | immutable fit id, when a live index exists |
| `x-switchboard-task` | `task_type/difficulty` |
| `x-switchboard-tie-broken-on` | `cost` or `latency` when quality intervals overlapped |
| `x-switchboard-decide-ms` | measured decision time |
| `x-switchboard-request-id` | id written to `route_decision` |

### Errors

The OpenAI envelope is load-bearing. Clients discover capabilities by parsing
failures, and FastAPI's default `{"detail": ...}` breaks every stock SDK:

```json
{"error": {"type": "...", "message": "...", "param": null, "code": "..."}}
```

`no_feasible_model` is a 400, not a 503: the request asked for a combination of
context, modality, schema, residency and lane that no endpoint can satisfy. The
body includes which constraint eliminated how many candidates.

A spend-cap 429 with no retry-after is `budget_exceeded` (402) and is never
retried. A policy refusal is never failed over to another provider.

### Decision latency

Measured against the 25ms budget, 658 endpoints, 45 requests spanning multiple
index-refresh windows:

```
p50 3.77ms   p95 6.15ms   p99 7.01ms   max 7.34ms
```

Refreshing the index synchronously on whichever request found the view expired
produced p50 4.66ms against p95 57ms. A budget only the unlucky request violates
is still violated, so refresh runs off the request path (`IndexCache`, 30s TTL).

## How a request is routed

Four deterministic stages, no LLM call anywhere on this path.

0. **Override / stickiness.** An explicit model id short-circuits. A pinned
   session returns the same endpoint.
1. **Classify.** Local, zero tokens. `lexical_classifier` until the exemplar
   table is populated; `knn_classifier` is the real one. Fails *open* to
   `general` when confidence is below `min_conf` (0.55). A classifier outage
   must degrade, never guess.
2. **Hard filter.** A constraint solver, not a ranker. Context (prompt +
   `max_tokens`, not prompt alone), tools, schema, vision, ZDR, covered-model
   incompatibility, lane, allowed providers, open circuit. Each elimination
   reason is recorded -- that is the counterfactual half of the log.
3. **Score.** Weighted z-scores over a read-only index lookup. Cold candidates
   use the static tier table and can never be lucky. Overlapping bootstrap
   intervals are a **tie**; the decision falls to cost, then p95. Unpriced
   endpoints are costed at 1.5x the dearest *priced* candidate and carry
   `priced: false` into the log -- an unknown price is not a low price.
4. **Cascade.** Only where a deterministic verifier exists (`code_gen`, `sql`,
   `structured_extract`, `tool_loop`, `classify_route`). Never on a judge.
   Off in the seeded `v1` policy (`cascade: false`).

Every decision writes `route_decision` with the full candidate set, each
candidate's score *at that moment*, the immutable `fit_id`, which filter
eliminated each reject, and the selection propensity. None of that can be
backfilled (Door 1).

## Catalog

The routing unit is an **endpoint** -- `(model, provider, path, quantization)` --
never a model id. The same open-weight weights served at different quantization
by different hosts is empirically a different model.

Three clocks, three failure modes:

- stale **prices** lose money silently and can invert a cost ranking with no
  error anywhere, so a price change needs **two-source agreement** before it
  takes routing effect
- stale **capabilities** produce hard 400s, which are at least loud
- stale **quality** produces bad routing nobody ever detects

Raw payloads are snapshotted verbatim first, so the catalog can be re-derived
without re-polling and a parser bug is repairable rather than a lost fetch.

| Source | Auth | What it contributes |
|---|---|---|
| OpenRouter `/api/v1/models` | none | prices, capabilities, the bulk of the catalog |
| OpenRouter `/api/v1/endpoints/zdr` | none | zero-data-retention set |
| Vercel AI Gateway `/v1/models` | none | second source for two-source price agreement |
| Anthropic `/v1/models` | `ANTHROPIC_API_KEY` | genuine capabilities object |
| OpenAI `/v1/models` | `OPENAI_API_KEY` | almost nothing -- five fields, none describing capability |
| Vendored LiteLLM registry | none (pinned SHA `4307b34`) | fills gaps; never overwrites a live poll |

The vendored registry is Decision #4: MIT, standalone, **3,165 entries**, pinned
by commit. A rising conflict count is the signal that the SHA has gone stale.

`cost_fn` is a function of `(endpoint, prompt tokens, expected output, now)`,
not a cached $/token. Four non-flat shapes are live:

1. **Time-of-day** -- DeepSeek peak windows; `utc_start`/`utc_end` are HHMM
   integers and a window may wrap midnight (`1000 -> 100`).
2. **Input-length bands** -- Qwen; live multipliers are 1x / 2x / 2.5x, not the
   plan's 1x / 3.3x / 6.7x.
3. **Cliffs** -- xAI reprices *every* token once the prompt reaches 200k.
4. **Tokenizer skew** -- handled by `char_to_token`, never inside a rate.

Naive datetimes are rejected. `astimezone()` on a naive timestamp reads as
local, which on a UTC-6 host lands on the wrong side of DeepSeek's peak for a
quarter of the day.

### What P0 gives you on day one

A queryable, always-current catalog of every model, price, capability and
context window across the reachable providers -- **before any eval data exists**.
Measured on 2026-08-21:

| | |
|---|---|
| Endpoints | 658 (422 OpenRouter + 236 Vercel) |
| Models / families | 548 / 86 |
| Prices confirmed by two sources | 34 (621 awaiting corroboration) |
| ZDR endpoints | 75 |
| Raw / summary / no chain-of-thought | 136 / 327 / 195 |
| Registry gaps filled / conflicts reported | 156 / 110 |

## Control plane

Nothing here is latency-sensitive. The harness image holds only the eval virtual
key, runs unprivileged (`cap_drop: ALL`, `no-new-privileges`), and publishes no
ports. Every eval framework executes arbitrary grader code; this must not run on
the host holding provider keys with live money attached.

### Harness

```
plan -> pre-flight -> authorize -> dispatch -> write
```

Everything before `dispatch` runs without a single provider call. `plan_sweep`
builds the grid; `preflight_report` prints what a sweep would cost; `authorize`
enforces the per-run cap, the per-endpoint cap, and the kill switch.
`HARNESS_KILL_SWITCH` is read at call time, not frozen at import -- otherwise it
is a deploy, not a kill switch.

```bash
docker compose --profile control run --rm harness
docker compose --profile control run --rm harness \
  python -m switchboard.harness.run --kind full
```

`--kind` is `smoke` (~5% of the grid), `full`, or `deep`. `k` defaults to 3:
there is no deterministic eval available on current flagships, so every score
needs repeats with intervals.

`--dispatch` requires `--limit` unless `--allow-full`. The first slice is
`--kind smoke --limit 2 --k 3 --dispatch`. A catalog-sized run is refused so a
60% pass cannot move the index. See
[Implemented, not yet exercised live](#implemented-not-yet-exercised-live).

What a sweep would cost, from the harness's own pre-flight (658 endpoints, 5%
smoke, k=3): **124,362 calls, $38.11**. The Batch API accounts for exactly half
of the untaken cost.

### Task types

A task type earns a slot only if you actually send that shape of request. Public
benchmarks live in the `calibration` split and **never** drive routing.

| id | Grader | Verifiable | What it measures |
|---|---|---|---|
| `code_gen` | executable | yes | unit tests in a sandbox |
| `code_review` | programmatic | no | seeded-bug recall + false-positive rate |
| `sql` | executable | yes | execute against a golden resultset |
| `structured_extract` | executable | yes | JSON Schema + field F1 |
| `long_summarize` | judge | no | needle recall, then a judge |
| `tool_loop` | programmatic | yes | reached goal state in <= N calls |
| `classify_route` | programmatic | yes | exact label match -- cheap-tier qualifier |
| `latency_chat` | judge | no | pairwise judge + hard p95 gate |
| `general` | programmatic | no | classifier fail-open default |

Graders prefer executable, then programmatic, then a judge. A judge is last
resort. `validate_grader` exists because a suspiciously flat ceiling across
unequal models is treated as a harness bug until proven otherwise.

Only model-attributable outcomes move quality (`scored`, `refused`,
`schema_invalid`, `degraded`). A 429 is reliability, never a wrong answer. A
sandbox that would not start is `harness_error` and is excluded entirely.

### Fit

The index is derived. Drop the table and nothing is lost but compute (Door 2).
A fit only goes live if the run met quorum -- publishing a 60%-complete sweep
produces an index reflecting whichever providers happened to be up.

Quality is an IRT sigmoid with:

- bootstrap that resamples **items**, not attempts
- hierarchical shrinkage toward a family/tier prior; a cell's own prior
  **excludes that cell** and falls back family -> task -> global, so a
  single-member family cannot shrink a lucky 1.0 onto itself
- Wilson intervals below ~200 items

### Scheduler

Enabled with `--profile control`. Rolls partitions immediately on boot -- a
container restarted after a long outage must not take writes before the current
month's partition exists. Postgres creates no partitions automatically, and an
unmatched insert is a hard error.

| Job | Cadence | Notes |
|---|---|---|
| `roll_partitions` | daily (critical) | three months ahead; a missed roll stops every write to `attempt`, `route_decision`, `prod_outcome`, and `probe_result` |
| `sync_catalog` | 6 hours | poll, snapshot, reconcile |
| `check_price_freshness` | daily | expiries within 30 days, unconfirmed, missing |
| `discover_new_models` | daily | Anthropic dateless ids are pinned snapshots and never silently upgrade |
| `check_t0_coverage` | daily | Door 4: sends a limited T0 slice (`T0_PROBE_LIMIT`, default 2), not only a warning |
| `probe_compat` | daily | advertised surfaces -> `compat_probe` + `provider.live_surfaces` (`COMPAT_PROBE_LIMIT`, default 8) |
| `prune_sessions` | daily | expired `session_pin` rows |
| `rebuild_index` | weekly | `fit.build(go_live=True)` |

## Configuration

Copy [`.env.example`](.env.example). `.env` is gitignored. Provider keys live
there or in a secret manager -- never in the database.

| Variable | Default | Role |
|---|---|---|
| `POSTGRES_PASSWORD` | (required) | shared by `db` and `migrate` |
| `POSTGRES_PORT` | `5439` | host port; container stays 5432 |
| `LITELLM_SALT_KEY` | (required) | Door 3; generate once, never change |
| `LITELLM_MASTER_KEY` | (required) | transport master key; router uses it as `TRANSPORT_API_KEY` |
| `LITELLM_EVAL_KEY` | (required) | separate virtual key for the harness |
| `ROUTER_PORT` | `4000` | data-plane callers |
| `TRANSPORT_PORT` | `4001` | LiteLLM; not the thing clients should hit |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / ... | empty | first-party catalog + dispatch |
| `VERCEL_AI_GATEWAY_API_KEY` | empty | LiteLLM `vercel_ai_gateway/` completions; listing needs none |
| `STORE_PROMPTS_IN_SPEND_LOGS` | `false` | Door 6; on, Postgres is a prompt lake |
| `HARVEST_SAMPLE_RATE` | `0.02` | only `harvest_queue` holds production prompt text |
| `COT_RETENTION_RAW` | `raw` | Door 5; open weights |
| `COT_RETENTION_SUMMARY` | `none` | Door 5; closed-model summaries |
| `HARNESS_USD_CAP_PER_RUN` | `250` | authorize() raises rather than warns |
| `HARNESS_USD_CAP_PER_ENDPOINT` | `25` | one runaway endpoint cannot consume a run |
| `HARNESS_KILL_SWITCH` | `false` | read at call time |
| `HARNESS_USE_BATCH_API` | `true` | flat 50%, stacks with caching |
| `SWITCHBOARD_DSN` | see `config.py` | required on the host; set inside Compose |
| `ROUTER_DECIDE_BUDGET_MS` | `25` | recorded on every decision, not asserted |

Opaque reasoning blobs (`signature`, `encrypted_content`, `thoughtSignature`,
`redacted_thinking.data`) are never stored unless a request actually
round-trips them.

## Compose services

```bash
docker compose up -d db migrate transport router          # data plane
docker compose --profile control up -d scheduler          # plus the clock
docker compose --profile control run --rm harness         # one-shot job
docker compose --profile scale up -d redis                # >1 router replica
```

| Service | Plane | Restart | Notes |
|---|---|---|---|
| `db` | shared | unless-stopped | `pgvector/pgvector:0.8.6-pg18`, ICU `en-US` |
| `migrate` | shared | no | ledgered, one transaction per file; editing an applied file is a hard error |
| `transport` | data | unless-stopped | LiteLLM `v1.97.0` on the `litellm` database |
| `router` | data | unless-stopped | FastAPI, unprivileged uid 10001 |
| `harness` | control | no | one-shot; `unless-stopped` would crash-loop every refusal |
| `scheduler` | control | unless-stopped | same image as harness |
| `redis` | scale | unless-stopped | session pins and explore budgets are per-process until then |

## Schema and migrations

`db/migrations/` is applied once each via `schema_migration`. Each file runs in
a single transaction. `CREATE TYPE` has no `IF NOT EXISTS`; without the ledger,
any restart failed on `type "lane" already exists` and took down every service
that depends on migrate completing.

`db/init/` runs once per volume, at initdb, before any service can connect. It
creates the separate `litellm` database. Initdb scripts never run again after
the first volume create -- that is why migrations are a service, not an init
script.

Parents that must have partitions: `attempt`, `route_decision`, `prod_outcome`,
`probe_result`. The same migration that creates them ships `roll_partitions()`.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

No database and no network required. They cover the parts where a mistake is
*silent* rather than loud: the four pricing shapes, lane feasibility, the
winner's-curse gate, the tie rule, bootstrap-over-items, the outcome taxonomy,
grader validation, and the unpriced-as-expensive rule.

The router and harness images have actually been built. Pins in
`requirements-*.txt` were resolved against PyPI on 2026-08-21 --
`pandas==2.3.4` does not exist, and an invented pin failed the harness image.

## Repository layout

```
db/migrations/          schema; applied once each via a ledger, in a transaction
db/init/                creates LiteLLM's SEPARATE database
config/litellm.yaml     transport only -- no routing decisions
docker/                 router.Dockerfile and harness.Dockerfile
switchboard/
  pricing.py            cost_fn -- all four non-flat pricing shapes
  catalog/              poll, snapshot, reconcile, two-source price agreement
  router/               DATA PLANE: four stages, error envelope, both wire formats
  harness/              CONTROL PLANE: graders, outcome taxonomy, cost pre-flight
  fit/                  IRT sigmoid, bootstrap CIs, hierarchical shrinkage
  probes/               frozen probe set and the T0 baseline (Door 4)
  scheduler/            partition roll-forward, tiered cadence, freshness checks
vendor/                 LiteLLM model registry, pinned by commit SHA (MIT)
tests/                  silent-failure cases; no DB, no network
examples/               offline + live walkthroughs of the whole stack
routing-plan.html       the plan this build implements
DECISIONS.md            one-way doors and live contradictions
```

## Design doors

Documented fully in [`DECISIONS.md`](DECISIONS.md). The short version:

| Door | Default taken | Why it is one-way |
|---|---|---|
| 1 | log the full counterfactual on every request | cannot be backfilled; without it every policy change needs a live A/B |
| 2 | keep raw attempts | drop them and you cannot change the aggregation formula without re-paying the sweep |
| 3 | `LITELLM_SALT_KEY` generated before first model | cannot be rotated afterwards |
| 4 | seal the probe set and take T0 before serving | a baseline cannot be reconstructed from traffic a later policy already routed |
| 5 | raw traces on open weights, nothing on closed summaries | turning retention *off* later cannot un-collect; the reverse is free |
| 6 | prompts off in spend logs; hash always; text only in `harvest_queue` | on, Postgres is immediately in scope for retention, encryption, DSARs |

## Implemented, not yet exercised live

The first-slice paths are in the tree. They have not been run against a
provider. Provider keys in `.env` are still empty. **No cell reflects a real
model's quality.**

### What is built

- First-slice `dispatch()` -- inspect_ai or a direct transport POST, refused
  unless `--limit` is set (or `--allow-full`). A catalog-sized run cannot
  move the index.
- `python -m switchboard.harness.seed_cases` -- frozen `test_case` rows.
- `python -m switchboard.catalog.litellm_register` -- POST `/model/new`.
- `python -m switchboard.catalog.verify` -- documented fixtures; `--live`
  snapshots a real payload when a key exists.
- T0 runner (`python -m switchboard.probes.runner`) and compat-probe writer
  (`python -m switchboard.probes.compat`) -- advertised surfaces into
  `compat_probe` and `provider.live_surfaces`.
- Section 12 helpers (`python -m switchboard.harness.smokes`).

### What is still unrun

- **No live sweep.** Keys were empty when dispatch was wired. `attempt` has no
  real scored rows -- only synthetics from tests, if any.
- **No T0 origin** (Door 4). The runner exists; no probe has been sent. The
  scheduler still reports the catalog as missing an origin. A drift figure
  now would be a rate with no start point.
- **No `compat_probe` rows.** The writer exists; it has never POSTed a live
  surface check, so `live_surfaces` is unpopulated.
- **Anthropic and OpenAI catalog parsers** are written against documented
  shapes and have never been checked against a live JSON payload.
- **Graders and the outcome taxonomy** are unit-tested. They have never seen
  a real 429, a real truncation, or a real refusal.
- **Section 12's empirical checklist is mostly unrun.** Two items were settled:
  `halfvec(3072)` HNSW builds and `vector(3072)` does not (`ERROR: column cannot
  have more than 2000 dimensions`), and an unmatched partition insert is a hard
  error. The rest need keys.

### How to run the first slice

Needs Compose up, catalog synced, LiteLLM models registered, and at least one
provider key. Does not move the index:

```bash
python -m switchboard.harness.seed_cases
python -m switchboard.catalog.litellm_register --limit 8
python -m switchboard.harness.run --kind smoke --limit 2 --k 3 --dispatch
```

Related, still not a sweep:

```bash
python -m switchboard.catalog.verify
python -m switchboard.probes.compat --limit 8 --dry-run
python -m switchboard.probes.runner --limit 2 --dry-run
python -m switchboard.harness.smokes
```

Do not pass `--allow-full` until the first slice has written `attempt` rows.
A 60% run must not move the index.
