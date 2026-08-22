-- 005 · routing: counterfactual log, sessions, policy, production outcomes
-- Door 1: propensities CANNOT be backfilled. Every column here is written from
-- the very first request or off-policy evaluation is permanently unavailable.

CREATE TABLE policy (
  version       text PRIMARY KEY,
  created_at    timestamptz NOT NULL DEFAULT now(),
  -- weights per auto-mode: auto / auto:cheap / auto:quality / auto:fast
  weights       jsonb NOT NULL,
  min_conf      numeric NOT NULL DEFAULT 0.55,
  min_n         int    NOT NULL DEFAULT 30,   -- §3 eligibility gate before a cell may win
  explore_bonus numeric NOT NULL DEFAULT 0.05,
  explore_budget_frac numeric NOT NULL DEFAULT 0.02,
  session_ttl_s int    NOT NULL DEFAULT 1800,
  cascade       bool   NOT NULL DEFAULT false,
  floors        jsonb  NOT NULL DEFAULT '{}'::jsonb,
  live          bool   NOT NULL DEFAULT false
);
CREATE UNIQUE INDEX policy_one_live ON policy ((true)) WHERE live;

CREATE TABLE route_decision (
  id            bigserial,
  at            timestamptz NOT NULL DEFAULT now(),
  session_id    uuid NOT NULL,
  request_id    text NOT NULL,
  fit_id        uuid,                        -- exactly which index version decided this
  policy_version text NOT NULL,
  auto_mode     text NOT NULL,
  task_type_id  text,
  classifier_conf numeric,
  difficulty    smallint,
  -- [{endpoint_id, filter_that_killed_it}] -- the counterfactual half nobody logs
  eliminated    jsonb NOT NULL,
  -- [{endpoint_id, utility, quality, quality_lo, quality_hi, cost, p95, source}]
  candidates    jsonb NOT NULL,
  chosen_endpoint_id bigint NOT NULL,
  -- Door 1. P(choosing this | policy). Off-policy evaluation is impossible without it.
  propensity    numeric NOT NULL CHECK (propensity > 0 AND propensity <= 1),
  reason        text NOT NULL,               -- 'explicit','sticky','index','static_tier','cascade'
  tie_broken_on text,                        -- §3b: 'cost' | 'latency' | NULL
  decide_ms     numeric,                     -- the p50<25ms budget, measured not assumed
  escalate_to_endpoint_id bigint,
  PRIMARY KEY (id, at)
) PARTITION BY RANGE (at);
CREATE INDEX ON route_decision (session_id, at DESC);
CREATE INDEX ON route_decision USING brin (at);

-- §5 stage 0. Routing is a per-CONVERSATION decision: switching models on turn two
-- throws away the prompt cache and re-pays full input price, which can make the
-- "cheaper" model more expensive in aggregate.
CREATE TABLE session_pin (
  session_id    uuid PRIMARY KEY,
  endpoint_id   bigint NOT NULL REFERENCES endpoint(id),
  pinned_at     timestamptz NOT NULL DEFAULT now(),
  expires_at    timestamptz NOT NULL
);
CREATE INDEX ON session_pin (expires_at);

-- §4 inversion: production-derived signals are cheaper than the harness, match the
-- real traffic distribution, cannot be gamed by a vendor, and don't leak the
-- held-out set. Wired in AT THE SAME TIME as the harness, not a later phase.
CREATE TABLE prod_outcome (
  id            bigserial,
  at            timestamptz NOT NULL DEFAULT now(),
  decision_id   bigint NOT NULL,
  decision_at   timestamptz NOT NULL,        -- carries the partition key across
  endpoint_id   bigint NOT NULL,
  schema_ok     bool,
  tool_ok       bool,
  retried       bool,
  regenerated   bool,
  user_edited   bool,
  downstream_tests_passed bool,
  latency_ms    int, ttft_ms int,
  tok_in int, tok_out int, tok_cached_in int, tok_reasoning int,
  usd_cost      numeric(12,6),
  outcome       text NOT NULL,               -- same taxonomy as attempt.outcome
  error_class   text,
  -- Door 6 middle path: prompts are NOT stored wholesale. A hash always; the text
  -- only when this row has been selected for harvest into the rolling split.
  prompt_sha    text NOT NULL,
  harvested     bool NOT NULL DEFAULT false,
  PRIMARY KEY (id, at)
) PARTITION BY RANGE (at);
CREATE INDEX ON prod_outcome (endpoint_id, at DESC);
CREATE INDEX ON prod_outcome USING brin (at);

-- Door 6 middle path made explicit: the ONLY place production prompt text lives.
-- Entering this table is a deliberate, logged act with a reason attached.
CREATE TABLE harvest_queue (
  id            bigserial PRIMARY KEY,
  at            timestamptz NOT NULL DEFAULT now(),
  prompt_sha    text NOT NULL UNIQUE,
  prompt        jsonb NOT NULL,
  reason        text NOT NULL CHECK (reason IN ('failure','low_conf','no_feasible','disagreement','hard')),
  task_type_id  text,
  promoted_test_case_id bigint REFERENCES test_case(id),
  redacted      bool NOT NULL DEFAULT false
);
