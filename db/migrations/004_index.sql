-- 004 · the index: immutable versioned fits of derived cells
-- Rebuildable from `attempt` alone. If this table were dropped, nothing is lost
-- except compute -- which is the property that makes Door 2 worth paying for.

CREATE TABLE fit (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  built_at      timestamptz NOT NULL DEFAULT now(),
  method        text NOT NULL DEFAULT 'irt_sigmoid_bootstrap',
  -- §3: performance = sigmoid(discrimination * (capability - difficulty)),
  -- uncertainty from bootstrap resampling ITEMS (Epoch AI's published method).
  params        jsonb NOT NULL DEFAULT '{}'::jsonb,
  n_attempts    bigint NOT NULL,
  attempts_through timestamptz NOT NULL,
  -- The index only ever becomes live if the underlying run met quorum (§4).
  live          bool NOT NULL DEFAULT false,
  notes         text
);
CREATE UNIQUE INDEX fit_one_live ON fit ((true)) WHERE live;

CREATE TABLE index_cell (
  fit_id        uuid NOT NULL REFERENCES fit(id) ON DELETE CASCADE,
  endpoint_id   bigint NOT NULL REFERENCES endpoint(id),
  task_type_id  text NOT NULL REFERENCES task_type(id),
  difficulty    smallint NOT NULL,
  n_scored      int NOT NULL,                -- the eligibility gate lives here
  n_infra_fail  int NOT NULL,                -- surfaced separately, NEVER as quality
  quality_raw   numeric NOT NULL,            -- observed mean
  -- §3 winner's curse: argmax over hundreds of under-sampled cells systematically
  -- selects whichever model got lucky, making the router WORSE THAN RANDOM on the
  -- tail. Shrunk toward the family/tier prior. Required property, not a v2 refinement.
  quality       numeric NOT NULL,
  quality_lo    numeric NOT NULL,            -- bootstrap 95%, resampling ITEMS
  quality_hi    numeric NOT NULL,
  irt_capability numeric,
  irt_discrimination numeric,
  p50_latency_ms int, p95_latency_ms int, p50_ttft_ms int,
  usd_per_case  numeric(12,6),
  refusal_rate  numeric, schema_ok_rate numeric, tool_ok_rate numeric,
  norm_loss     bool,                        -- did Lane A lose fidelity vs Lane B?
  PRIMARY KEY (fit_id, endpoint_id, task_type_id, difficulty)
);
CREATE INDEX ON index_cell (fit_id, task_type_id, difficulty);

-- §3 "Pair everything." Paired deltas on IDENTICAL items with their own interval.
-- Never overlap two independently-computed marginal CIs -- the single largest
-- free variance reduction available, and it is always available to a router.
CREATE TABLE paired_delta (
  fit_id        uuid NOT NULL REFERENCES fit(id) ON DELETE CASCADE,
  endpoint_a    bigint NOT NULL REFERENCES endpoint(id),
  endpoint_b    bigint NOT NULL REFERENCES endpoint(id),
  task_type_id  text NOT NULL REFERENCES task_type(id),
  difficulty    smallint NOT NULL,
  n_common      int NOT NULL,                -- items BOTH were scored on
  delta         numeric NOT NULL,            -- mean(a) - mean(b) on common items
  delta_lo      numeric NOT NULL,
  delta_hi      numeric NOT NULL,
  tie           bool NOT NULL,               -- interval contains zero
  PRIMARY KEY (fit_id, endpoint_a, endpoint_b, task_type_id, difficulty),
  CHECK (endpoint_a < endpoint_b)
);

-- §3 hierarchical shrinkage target. Computed per fit, per (family,tier,task,difficulty).
CREATE TABLE shrinkage_prior (
  fit_id        uuid NOT NULL REFERENCES fit(id) ON DELETE CASCADE,
  family_id     bigint NOT NULL REFERENCES model_family(id),
  task_type_id  text NOT NULL REFERENCES task_type(id),
  difficulty    smallint NOT NULL,
  prior_mean    numeric NOT NULL,
  prior_n       numeric NOT NULL,            -- pseudo-count controlling shrinkage strength
  PRIMARY KEY (fit_id, family_id, task_type_id, difficulty)
);

-- §5 cold start: the hand-written static tier table is the PRIMARY path.
-- The index only ever OVERRIDES it where n clears the min-n gate.
CREATE TABLE static_tier (
  task_type_id  text NOT NULL REFERENCES task_type(id),
  tier          text NOT NULL,
  utility       numeric NOT NULL,
  PRIMARY KEY (task_type_id, tier)
);
