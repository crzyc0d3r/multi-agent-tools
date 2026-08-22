# Decisions

Choices this build made that the plan left open, plus the places live evidence
contradicted the plan. Everything here is either a one-way door or something a
future reader will otherwise assume was arbitrary.

## Door 5 — reasoning-trace retention

**Default taken: raw on open weights, nothing on closed endpoints.**

```
COT_RETENTION_RAW=raw        # DeepSeek + self-hosted: cheap, unencumbered
COT_RETENTION_SUMMARY=none   # Anthropic/OpenAI/Gemini/xAI summaries: not stored
```

Opaque blobs (`signature`, `encrypted_content`, `thoughtSignature`,
`redacted_thinking.data`) are **never** stored unless a request actually
round-trips them. They are model-tied, must be stripped on model switch, and the
provider says plainly not to parse them.

Summaries are the expensive, weakly-informative middle: text alone runs to
hundreds of GB/year at full volume, it is produced by a *separate summariser
model* that is not version-pinned and whose changes are not announced, and it
supports within-endpoint longitudinal comparison only. `none` is reversible —
turn it on and the data accrues from that day. The reverse is not true, so the
conservative direction is the one that keeps a choice available.

`endpoint.cot` records which tier each endpoint actually is. Live catalog data as
of 2026-08-21: **136 raw, 327 summary, 195 none** across 658 endpoints. That is
the section 7 inversion measured rather than assumed — raw traces exist on about
one endpoint in five here, and on those endpoints the weights are pinned, so
model drift is zero by construction.

## Door 6 — prompt retention

**Default taken: off, with the middle path wired in from the start.**

`store_prompts_in_spend_logs: false`. On, Postgres becomes a full
prompt/response lake immediately in scope for retention policy, encryption, DSARs
and breach exposure. Off with no middle path kills the flywheel.

So the middle path is not optional and not retrofittable — it is the schema:

- `prod_outcome.prompt_sha` — a hash on **every** production request, always.
- `harvest_queue` — the **only** table holding production prompt text. A row
  enters it deliberately, with a `reason` attached (`failure`, `low_conf`,
  `no_feasible`, `disagreement`, `hard`), and is promoted into the rolling test
  split from there.

`HARVEST_SAMPLE_RATE=0.02` bounds the volume.

## Door 3 — LITELLM_SALT_KEY

Generated once into `.env` **before** the stack registered its first model, which
is the only window in which this is free. It cannot be rotated afterwards: change
it and every stored provider credential decrypts to garbage. Move it to a secret
manager before this leaves one machine.

The transport tag is pinned to `v1.97.0` (resolved: latest stable release,
2026-08-16, manifest verified). Not `main-stable` — deprecated, removal target
2026-09-01 — and never `:latest`.

## Lane contract — Option A

Two endpoints, one per wire format:

| Endpoint | Wire | Lanes reachable |
|---|---|---|
| `/v1/chat/completions` | OpenAI | Lane A only (normalized) |
| `/v1/messages` | Anthropic | Lane A and Lane B (passthrough) |

The plan's three options were A (separate endpoint, cheapest), B (translate
Anthropic→OpenAI in the router, expensive), C (Lane B is harness-only, a
capability limit). **A was taken as the plan recommends.**

B was rejected because it is precisely the stream state machine Decision #3
exists to avoid, back on the critical path — and `pause_turn` still has nowhere
honest to go. C was rejected because it makes extended thinking on current Claude
unavailable through the router entirely.

The consequence, stated out loud: **section 5's "one endpoint" claim takes an
asterisk.** It is one endpoint per wire format, two total. A caller on
`/v1/chat/completions` can never be handed Lane B bytes, because `lane` is
checked in the **hard filter** as a feasibility constraint, not scored as a
preference. `/v1/models` reports `reachable_on` per endpoint so a client does not
have to discover this by failing.

## Where live data contradicted the plan

The plan says twice that its price table is a point-in-time snapshot to be
re-resolved at build time. It was. Three divergences:

1. **Qwen input-length bands are 1× / 2× / 2.5×**, not the 1× / 3.3× / 6.7× the
   plan records (`qwen/qwen3-max-thinking`, live 2026-08-21). There is a test
   asserting the live values so the next divergence fails loudly.
2. **Both non-flat pricing shapes are expressed as `pricing.overrides[]`** on
   OpenRouter — `{utc_start, utc_end}` for time-of-day and `{min_prompt_tokens}`
   for bands and cliffs. `utc_start`/`utc_end` are HHMM integers and a window
   **wraps midnight** (DeepSeek's off-peak is `1000 → 100`). A naive
   `start <= now < end` silently drops the whole evening.
3. The vendored registry has **3,165 entries**, not 3,111. The 36 `supports_*`
   flags match exactly.

## Findings from actually running it

Four things only surfaced because the stack was stood up rather than described.

**LiteLLM's Prisma migration destroys a shared schema.** Pointed at the
Switchboard database, `litellm-database:v1.97.0` dropped every Switchboard table
— catalog, evidence, index, `route_decision`, and the migration ledger — and
replaced them with 71 `LiteLLM_*` tables. Observed directly, not theorised.
Decision #2 says take the data, not the code; that has to extend to the schema.
LiteLLM now gets its **own database** in the same instance (`db/init/`), so
spend logs stay joinable while Prisma can never reach a Switchboard table again.

**Migrations were not idempotent.** `CREATE TYPE` has no `IF NOT EXISTS`, so any
restart failed on `type "lane" already exists` and took down every service that
depends on migrate completing. Fixed with a `schema_migration` ledger: each file
applies once, in a transaction, and **editing an applied file is a hard error**
rather than a silent divergence between environments.

**Postgres 18 changed the volume mount point.** The data directory must be
mounted at `/var/lib/postgresql`, not `/var/lib/postgresql/data`; the old path
makes the container refuse to start (docker-library/postgres#1259).

**Shrinkage silently did nothing for a model alone in its family.** A family
prior pooled from a single-member family *is* that member's own mean, so a
10-sample cell scoring a perfect 1.0 came through the fit as a shrunk 1.0 — the
exact winner's-curse case shrinkage exists to prevent, and the case where a
brand-new model lands. The prior for a cell now **excludes that cell** and falls
back to the task-wide pool (family → task → global). Same cell after the fix:
1.0000 → 0.8367, while well-sampled cells move by under a point.

**Dependency pins were invented, not resolved.** `pandas==2.3.4` does not exist
(2.3.3, then 3.0.0), and the harness image failed to build on it. Every pin in
`requirements-*.txt` is now resolved against PyPI and **both images have actually
been built** — the README quickstart is a command that has been run, not one that
looks plausible.

**The harness is a one-shot job, not a daemon.** Its Dockerfile CMD pointed at a
module that did not exist, and `restart: unless-stopped` would have turned every
completed run — and every refusal to dispatch — into a silent crash loop behind
the `control` profile. It is now `restart: "no"` and invoked explicitly with
`docker compose run --rm harness`.

**An unpriced endpoint was scored as free, so `auto:cheap` picked the most
expensive model in the catalog.** Found by running it: a `classify_route` request
in cheap mode selected `o3-pro`, a frontier model. 624 of 658 catalog endpoints
have no *confirmed* price (two-source agreement is required), `estimate_usd`
returned `Decimal(0)` for every one of them, and "free" beat every real price.

An unknown price is not a low price, and the failure is asymmetric: assuming free
routes cost-sensitive traffic straight at the dearest model available, while
assuming dear only forgoes one we could not price anyway. Unpriced endpoints are
now costed at 1.5x the dearest *priced* candidate, carry `priced: false` into the
decision log, and can never satisfy an explicit `max_usd` ceiling. After the fix:
cheap -> `gemini-2.5-flash-lite`, quality -> `o3-pro`, fast -> `kimi-k2`.

## Smaller calls

**Risk is z-scored like everything else.** The plan's pseudocode leaves the risk
term in raw units (0–2) beside three sigma-scale terms, which makes the four
weights non-comparable — `w.risk=0.6` would mean something different from
`w.quality=1.0` and nobody tuning the vector could tell.

**Cold and measured candidates share one quality scale.** A cold candidate is
scored at its static-tier value, so the tier table is genuinely the primary path
and a measured cell simply overrides the guess. A cold candidate can therefore
never be *lucky* — it gets its family's prior, never an observed outlier.

**`cost_fn` rejects naive datetimes.** Time-of-day pricing makes tz-awareness a
correctness property: `astimezone()` reads a naive timestamp as local, which on a
UTC-6 host lands on the wrong side of DeepSeek's peak boundary for a quarter of
the day — a 2× billing error that raises nothing.

**The kill switch is read at call time.** Read from frozen settings at import, it
could only be changed by restarting the process, which makes it a deploy rather
than a kill switch.

**Candidate ordering is deterministic.** `ORDER BY e.id` in the endpoint query
plus an id tiebreak in the sort. With a cold index dozens of endpoints share an
identical static-tier utility, so the argmax among them is settled by list
position — and an unordered SQL result would let a vacuum or plan change silently
alter which model identical traffic gets, indistinguishable from drift.

**Propensity is 1.0 for a unique argmax.** Selection is deterministic, so that is
the honest value; a fabricated softmax would make an off-policy estimator return
a confident wrong answer rather than a wide one. When many candidates tie exactly
(the cold-index case), the softmax share is recorded instead — a real observed
value of 0.041 on a 24-way tie.

**Index refresh runs off the request path.** Refreshing synchronously on whichever
request found the view expired produced p50 4.66ms against p95 57ms. A budget only
the unlucky request violates is still violated.
