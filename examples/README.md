# Samples

How the pieces are used together. Each script is meant to be read, then run.
`00` is offline. The rest assume the data plane is up and the catalog has been
synced. Completions need provider keys in LiteLLM; the **routing decision does
not**. A 502 on the body after `x-switchboard-*` headers (or a new
`route_decision` row) is the expected first-day outcome.

```
00  offline stages          no Docker, no keys -- the same route() the server runs
01  health + /v1/models     live fit, or static_tier_only?
02  auto modes              same prompt, four weight vectors
03  session stickiness      X-Session-Id, reason=sticky on turn two
04  constraints             zdr, allowed_providers, max_usd
05  task shapes             lexical classifier -> x-switchboard-task
06  OpenAI SDK              extra_body / extra_headers
07  lane contract           /v1/chat/completions vs /v1/messages
08  inspect the log         Door 1 counterfactual rows in Postgres
09  harness pre-flight      plan a sweep, print the bill, do not dispatch
10  together                1 through 6 in one walk
```

## First live slice

Dispatch is wired. It still refuses a catalog-sized run. Provider keys were
empty when this was written; these commands fail loudly until they are set.

```bash
# 1. Seed the handful of frozen test_case rows (idempotent)
python -m switchboard.harness.seed_cases

# 2. Register catalog rows with LiteLLM (POST /model/new). Needs
#    LITELLM_MASTER_KEY and a running transport. --limit keeps the first pass small.
python -m switchboard.catalog.litellm_register --limit 8

# 3. First dispatch. 2 endpoints, seeded cases, k=3. Writes attempt rows.
#    Host: set SWITCHBOARD_DSN and TRANSPORT_BASE_URL / TRANSPORT_API_KEY
#    (Compose harness already sets those from LITELLM_EVAL_KEY).
python -m switchboard.harness.run --kind smoke --limit 2 --k 3 --dispatch

# same, inside the harness image:
docker compose --profile control run --rm harness \
  python -m switchboard.harness.run --kind smoke --limit 2 --k 3 --dispatch
```

Related, still not a sweep:

```bash
python -m switchboard.catalog.verify          # documented fixtures; --live if keys exist
python -m switchboard.probes.compat --limit 8 --dry-run
python -m switchboard.probes.runner --limit 2 --dry-run
python -m switchboard.harness.smokes          # section 12 helpers; --live when ready
```

Do not pass `--allow-full` until the first slice has written `attempt` rows.
A 60% run must not move the index.

## Run

From the repo root, with `requirements-router.txt` installed (and
`requirements-harness.txt` if you want `09` / `10` against a real catalog):

```bash
python examples/00_offline_route.py
```

Then the live set:

```bash
docker compose up -d db migrate transport router
python -m switchboard.catalog.sync
python examples/10_together.py
```

Host-side scripts read `.env` and talk to Postgres on `${POSTGRES_PORT:-5439}`.
They set `SWITCHBOARD_DSN` themselves if you have not; `config.py`'s default
port is 5433 and will miss the Compose instance.

`06` optionally uses `pip install openai`. Without it, the same request is sent
with httpx.

## What "together" means

```
caller  --OpenAI or Anthropic wire-->  router :4000
                                         |  classify, filter, score
                                         |  write route_decision   (Door 1)
                                         v
                                      LiteLLM :4001  -->  providers
                                         ^
catalog.sync --> Postgres <-- scheduler / harness pre-flight
```

The router never evaluates a model on the request path. Quality, when it
exists, comes from a versioned fit the control plane published earlier. Until
then the static tier table is the primary path -- that is why `00` and `02`
already produce a real choice on an empty index.

## Honest gaps

- Dispatch is wired but has not been run against a real provider. `09` still
  stops after `authorize()`. `--dispatch` needs keys, a registered LiteLLM
  model, and `--limit`.
- `quality_floor` and `latency_budget_ms` are accepted on the request body and
  are not applied in `stages.py`. They are not demonstrated.
- A 502 from transport does not echo `x-switchboard-*` headers (the error
  handler only returns the OpenAI envelope). The live helpers then read the
  newest `route_decision` row, which was written before the upstream call.
