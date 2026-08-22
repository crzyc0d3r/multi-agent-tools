-- 006 · probes, drift, and the T0 baseline (Door 4)
-- "You cannot reconstruct a baseline retroactively from traffic that was already
--  being routed by a policy you have since changed -- and without it, every drift
--  number the system ever produces is a rate with no start point."

-- Frozen. 30-60 prompts per endpoint. Once sealed, edits create a NEW set version.
CREATE TABLE probe_set (
  id          bigserial PRIMARY KEY,
  version     text NOT NULL UNIQUE,
  sealed_at   timestamptz,
  n_prompts   int NOT NULL DEFAULT 0,
  samples_per_prompt smallint NOT NULL DEFAULT 10,  -- ~10 gives 77.4% median power (§7 tier 1)
  notes       text
);

CREATE TABLE probe_prompt (
  id          bigserial PRIMARY KEY,
  probe_set_id bigint NOT NULL REFERENCES probe_set(id),
  idx         smallint NOT NULL,
  prompt      jsonb NOT NULL,
  prompt_sha  text NOT NULL,
  kind        text NOT NULL CHECK (kind IN ('identity','format_compliance','metadata','consistency')),
  expect      jsonb,                          -- for format-compliance scoring
  UNIQUE (probe_set_id, idx)
);

-- One row per (endpoint, probe prompt, sample, run). Pairing is the whole point:
-- the same prompt compared to ITSELF across days removes prompt-difficulty variance.
CREATE TABLE probe_result (
  id            bigserial,
  at            timestamptz NOT NULL DEFAULT now(),
  run_id        uuid NOT NULL,
  endpoint_id   bigint NOT NULL,
  probe_prompt_id bigint NOT NULL,
  sample_idx    smallint NOT NULL,
  is_t0         bool NOT NULL DEFAULT false,  -- Door 4: the origin every rate is measured from
  -- Tier 0 (§7): free, already billed, 20/20 coverage, immune to the summariser
  -- confound, works even at the encrypted tier. If this can't beat the pass-rate
  -- detector on lead time, nothing downstream will.
  tok_out       int, tok_reasoning int, latency_ms int, ttft_ms int,
  stop_reason   text,
  refused       bool,
  redacted_thinking_present bool,
  format_ok     bool,
  answer_sha    text,                         -- for per-prompt agreement rate
  text_out      text,
  access_path   text NOT NULL,                -- OpenRouter forces summarized; direct omits
  thinking_config jsonb,
  cot_tier_seen cot_tier,
  PRIMARY KEY (id, at)
) PARTITION BY RANGE (at);
CREATE INDEX ON probe_result (endpoint_id, probe_prompt_id, at DESC);
CREATE INDEX ON probe_result (endpoint_id) WHERE is_t0;
CREATE INDEX ON probe_result USING brin (at);

-- §7 "one pre-registered multivariate statistic per endpoint per window" --
-- NOT a metric zoo. 20 endpoints x 8 task families x ~50 metrics is ~8,000 tests
-- per cycle; at alpha=0.05 daily that is ~400 false alerts/day and a muted monitor.
CREATE TABLE drift_test (
  id            bigserial PRIMARY KEY,
  at            timestamptz NOT NULL DEFAULT now(),
  endpoint_id   bigint NOT NULL REFERENCES endpoint(id),
  window_start  timestamptz NOT NULL,
  window_end    timestamptz NOT NULL,
  tier          smallint NOT NULL CHECK (tier BETWEEN 0 AND 4),
  statistic_name text NOT NULL,               -- pre-registered, one per endpoint per window
  statistic     numeric NOT NULL,
  -- Testing daily against a frozen baseline IS a sequential procedure: a fixed-alpha
  -- test run daily fires eventually with probability one. Always-valid inference only.
  e_value       numeric,
  wealth        numeric,                      -- running e-process wealth
  fired         bool NOT NULL DEFAULT false,
  baseline_probe_set text,
  n_samples     int NOT NULL,
  UNIQUE (endpoint_id, window_start, statistic_name)
);

-- §7: the tiers never de-rank an endpoint on their own; they buy LEAD TIME by
-- escalating probing. Only a paired outcome eval opens the circuit -- which is what
-- keeps a summariser change from taking a good model out of rotation.
CREATE TABLE endpoint_state_change (
  id            bigserial PRIMARY KEY,
  at            timestamptz NOT NULL DEFAULT now(),
  endpoint_id   bigint NOT NULL REFERENCES endpoint(id),
  from_state    endpoint_state NOT NULL,
  to_state      endpoint_state NOT NULL,
  trigger       text NOT NULL CHECK (trigger IN
                  ('tier0_alarm','tier1_alarm','outcome_eval_confirms',
                   'outcome_eval_clears','deep_reeval_passes','manual')),
  drift_test_id bigint REFERENCES drift_test(id),
  -- false alarms are logged AGAINST the detector's FPR, not quietly forgotten
  false_alarm   bool NOT NULL DEFAULT false,
  note          text
);

-- §10/§12: which surfaces and parameters does this endpoint STILL answer on?
-- Run on discovery AND continuously. xAI deprecating /v1/chat/completions will not
-- announce itself as a parameter error.
CREATE TABLE compat_probe (
  id            bigserial PRIMARY KEY,
  at            timestamptz NOT NULL DEFAULT now(),
  endpoint_id   bigint NOT NULL REFERENCES endpoint(id),
  check_name    text NOT NULL,
  passed        bool NOT NULL,
  http_status   int,
  detail        jsonb,
  UNIQUE (endpoint_id, check_name, at)
);

-- §6: typed relational node/edge tables, NOT a property blob. Recursive-CTE
-- traversal today, SQL/PGQ when PG19 ships, AGE later if Cypher ergonomics are
-- ever wanted -- with no migration in any of those directions.
CREATE TABLE trace_step (
  id            bigserial PRIMARY KEY,
  attempt_id    bigint NOT NULL,
  attempt_at    timestamptz NOT NULL,
  step_idx      smallint NOT NULL,
  kind          text NOT NULL,
  text          text,
  token_count   int,
  UNIQUE (attempt_id, attempt_at, step_idx)
);
CREATE TABLE trace_edge (
  id            bigserial PRIMARY KEY,
  src_step_id   bigint NOT NULL REFERENCES trace_step(id) ON DELETE CASCADE,
  dst_step_id   bigint NOT NULL REFERENCES trace_step(id) ON DELETE CASCADE,
  kind          text NOT NULL,
  UNIQUE (src_step_id, dst_step_id, kind)
);
-- WL feature vector per trace; similarity becomes a vector query in the pgvector
-- we already run. The WL HASH is canonical, not locality-sensitive -- it is stored
-- only to collapse exact duplicates, never to bucket for similarity.
CREATE TABLE trace_signature (
  attempt_id    bigint NOT NULL,
  attempt_at    timestamptz NOT NULL,
  wl_hash       text NOT NULL,
  wl_features   halfvec(1024),
  networkx_version text NOT NULL,             -- NetworkX changed WL hash output in v3.5
  PRIMARY KEY (attempt_id, attempt_at)
);
