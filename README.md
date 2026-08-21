# Switchboard

A self-hosted system that measures what models are actually good at, keeps that
in a live index, and routes each request to the model most likely to answer it
well at the lowest cost that clears the quality bar.

One compose stack, two planes. The **control plane** runs on a schedule and
produces evidence; the **data plane** reads the resulting index and serves
traffic. They never share a latency budget: the router *reads* a precomputed
index, it never evaluates anything live.

Implements [`routing-plan.html`](routing-plan.html). Read
[`DECISIONS.md`](DECISIONS.md) for the choices this build made and the places
live data contradicted the plan.

## Status

| Phase | State |
|---|---|
| **P0** skeleton and catalog | **built and running** |
| **P2** index and router | **built and running** |
| **P1** evidence | plan, cost pre-flight, caps, kill switch, graders, outcome attribution, the `samples_df()` → `attempt` writer and the fit pipeline are built and tested. **Dispatch is not implemented and the live sweep has never run** — it needs provider keys and real spend. |
| **P3** proof and feedback | schema and harvest path only |
| **P4** cascade and learned routing | cascade implemented and tested; the learned router needs 1,000–2,000 scored rows per domain that do not exist yet |
| **P5** optional surfaces | not built |

P3–P5 are gated on production traffic and a completed sweep, not on effort.

## Quickstart

```bash
cp .env.example .env
```

Then generate the secrets — `LITELLM_SALT_KEY` **cannot be rotated** once the
stack registers its first model (Door 3):

```bash
python -c "import secrets; print('LITELLM_SALT_KEY=' + secrets.token_urlsafe(48))"
```

Bring up the data plane:

```bash
docker compose up -d db migrate transport router
```

Populate the catalog. This needs **no credentials** — OpenRouter's and Vercel's
model endpoints are unauthenticated:

```bash
python -m switchboard.catalog.sync
```

Point any OpenAI client at it:

```bash
curl -s localhost:4000/v1/chat/completions -H 'content-type: application/json' -d '{"model":"auto","messages":[{"role":"user","content":"hello"}]}'
```

`model` is the routing directive: `auto`, `auto:cheap`, `auto:quality`,
`auto:fast`, or an explicit id to override. Response headers report the model
chosen, the fit version, and the reason.

## What P0 gives you on day one

A queryable, always-current catalog of every model, price, capability and context
window across the reachable providers — **before any eval data exists**.
Measured on 2026-08-21:

| | |
|---|---|
| Endpoints | 658 (422 OpenRouter + 236 Vercel) |
| Models / families | 548 / 86 |
| Prices confirmed by two sources | 34 (621 awaiting corroboration) |
| ZDR endpoints | 75 |
| Raw / summary / no chain-of-thought | 136 / 327 / 195 |
| Registry gaps filled / conflicts reported | 156 / 110 |

With an empty index the router still routes correctly off the hand-written static
tier table — that is the primary path, and the index only *overrides* it where a
cell clears the min-n gate.

## Layout

```
db/migrations/     schema; applied once each via a ledger, in a transaction
db/init/           creates LiteLLM's SEPARATE database (see DECISIONS.md)
switchboard/
  pricing.py       cost_fn -- all four non-flat pricing shapes
  catalog/         poll, snapshot, reconcile, two-source price agreement
  router/          DATA PLANE: four stages, error envelope, both wire formats
  harness/         CONTROL PLANE: graders, outcome taxonomy, cost pre-flight
  fit/             IRT sigmoid, bootstrap CIs, hierarchical shrinkage
  probes/          frozen probe set and the T0 baseline (Door 4)
  scheduler/       partition roll-forward, tiered cadence, freshness checks
vendor/            LiteLLM's model registry, pinned by commit SHA (MIT)
```

## The router

Four deterministic stages, no LLM call anywhere on the hot path.

0. **Override / stickiness** — routing is a per-*conversation* decision. Switching
   models on turn two throws away the prompt cache and re-pays full input price.
1. **Classify** — local, zero tokens. Fails *open* to a defined default.
2. **Hard filter** — a constraint solver, not a ranker. Context, modality, schema,
   residency, circuit state, and **lane**.
3. **Score** — weighted z-scores over a read-only index lookup. Overlapping
   confidence intervals are a **tie**, and the decision falls to cost, then p95.
4. **Cascade** — only where a *deterministic* verifier exists. Never on a judge.

Measured decision latency against the 25ms budget, 658 endpoints, 45 requests
spanning multiple index-refresh windows:

```
p50 3.77ms   p95 6.15ms   p99 7.01ms   max 7.34ms
```

## Testing

```bash
python -m pytest tests/ -q
```

131 tests, no database and no network required. They cover the parts where a
mistake is *silent* rather than loud: the four pricing shapes, lane feasibility,
the winner's-curse gate, the tie rule, bootstrap-over-items, the outcome
taxonomy, and grader validation.

What a sweep would cost, from the harness's own pre-flight (658 endpoints, 5% smoke,
k=3): **124,362 calls, $38.11** — and the Batch API accounts for exactly half of the
untaken cost, which is the plan's "skipping it doubles everything", quantified:

```bash
docker compose run --rm harness
```

## Not verified

- **No live sweep has run, and dispatch is not implemented.** No provider keys
  were available, so `attempt` holds only synthetic rows and no cell reflects a
  real model's quality. `switchboard/harness/run.py` raises rather than
  pretending — a harness that appears to run and writes nothing is worse than one
  that refuses.
- **No probe has ever been sent, so no endpoint has a T0 baseline** (Door 4). The
  probe set is sealed and the scheduler reports all 658 endpoints as missing an
  origin; until that is filled, any drift figure would be a rate with no start
  point.
- **`compat_probe` and `endpoint.live_surfaces` have no writer.** Section 12's
  surface-deprecation probe — the one that would catch xAI retiring
  `/v1/chat/completions` — is schema only.
- **The Anthropic and OpenAI catalog parsers are unverified** against a live
  response — written against documented shapes and marked as such in the source.
- **Every `switchboard/harness/` module is unexercised against a real provider.**
  The graders and the outcome taxonomy are unit-tested; they have never seen a
  real 429, a real truncation, or a real refusal.
- **Section 12's empirical checklist is mostly unrun.** Two items were settled:
  `halfvec(3072)` HNSW builds and `vector(3072)` does not (`ERROR: column cannot
  have more than 2000 dimensions`), and an unmatched partition insert is a hard
  error. The rest need keys.
