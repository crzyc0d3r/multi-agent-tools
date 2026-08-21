-- 003 · evidence: test cases, runs, attempts
-- Door 2: raw per-item attempts and full responses. Once discarded you cannot
-- change the aggregation formula, re-grade, or recompute an interval without
-- re-running and re-PAYING for the entire sweep.

CREATE TABLE task_type (
  id          text PRIMARY KEY,              -- 'code_gen','sql','structured_extract',...
  grader_kind text NOT NULL CHECK (grader_kind IN ('executable','programmatic','judge')),
  verifiable  bool NOT NULL DEFAULT false,   -- §5 cascade is only honest where this is true
  description text
);

CREATE TABLE test_case (
  id            bigserial PRIMARY KEY,
  task_type_id  text NOT NULL REFERENCES task_type(id),
  -- §4 contamination: mirror SWE-bench-Live's split architecture.
  --   frozen  -> longitudinal comparability, never changes
  --   rolling -> authored from OUR OWN production traffic (the flywheel, §8 P3)
  --   calibration -> public benchmarks, SANITY-CHECK ONLY, never drives routing
  split         text NOT NULL CHECK (split IN ('frozen','rolling','calibration')),
  difficulty    smallint NOT NULL CHECK (difficulty BETWEEN 1 AND 5),
  prompt        jsonb NOT NULL,
  grader        jsonb NOT NULL,              -- {kind, tests|golden|schema|rubric_id}
  canary        text,                        -- §4 contamination canary string
  -- §4: run the private set only over zero-data-retention routes or you burn it.
  private       bool NOT NULL DEFAULT false,
  prompt_sha    text NOT NULL,
  source        text,                        -- 'routerbench','epoch','harvest','authored'
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON test_case (task_type_id, split, difficulty);
CREATE UNIQUE INDEX ON test_case (prompt_sha, task_type_id);

CREATE TABLE run (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  started_at    timestamptz NOT NULL DEFAULT now(),
  finished_at   timestamptz,
  kind          text NOT NULL CHECK (kind IN ('smoke','full','deep','probe','backfill','seed')),
  -- §4 completeness quorum: if a run dies at 60% the index does NOT move, or you
  -- publish a fit reflecting whichever providers happened to be up.
  planned_attempts int NOT NULL DEFAULT 0,
  completed_attempts int NOT NULL DEFAULT 0,
  quorum_met    bool NOT NULL DEFAULT false,
  -- §4 cost control: estimate BEFORE dispatch, hard caps, global kill switch.
  usd_estimated numeric(12,4),
  usd_cap       numeric(12,4),
  usd_actual    numeric(12,4),
  killed_reason text,
  batch_api     bool NOT NULL DEFAULT true,
  notes         jsonb NOT NULL DEFAULT '{}'::jsonb
);

-- THE evidence table. Partitioned by range on started_at.
-- Postgres rule, not style: a partitioned table's PK must contain every
-- partition-key column -> PK is (id, started_at). Nothing can FK to attempt.id.
CREATE TABLE attempt (
  id            bigserial,
  started_at    timestamptz NOT NULL,
  run_id        uuid NOT NULL,
  endpoint_id   bigint NOT NULL,             -- (model,provider,endpoint,quant), NOT a model id
  test_case_id  bigint NOT NULL,
  sample_idx    smallint NOT NULL,           -- k samples; no deterministic eval exists (§4)

  -- THE load-bearing column. A 429 is not a wrong answer.
  outcome       text NOT NULL CHECK (outcome IN (
                  'scored',                                    -- model-attributable -> moves quality
                  'refused','schema_invalid','degraded',       -- model-attributable
                  'rate_limited','provider_error','timeout',   -- transport -> reliability only
                  'harness_error')),                           -- ours -> excluded from everything
  -- 'degraded' is the class naive harnesses miss: HTTP 200 with stop_reason=length,
  -- an empty content block, or a polite non-answer. Neither a pass nor an honest fail.
  score         numeric,                     -- NULL unless outcome='scored'
  latency_ms    int,
  ttft_ms       int,
  tok_in int, tok_out int, tok_cached_in int, tok_reasoning int,
  usd_cost      numeric(12,6),               -- computed from the pricing FN, not a constant
  response      jsonb,                       -- Door 2: lets you re-grade without re-spending

  -- ── PROVENANCE (§8 P0, "one-way doors ... cheapest item in the plan") ──────
  -- Without these, an identical model id reached two ways is silently averaged.
  access_path       text NOT NULL,           -- 'direct','openrouter','vercel','litellm'
  provider_model_id text NOT NULL,           -- what was ACTUALLY sent upstream
  api_path          text NOT NULL,
  lane              lane NOT NULL,
  -- §7 trap: display defaults to "omitted" on Opus 5/Sonnet 5/Fable 5/Mythos 5,
  -- and OpenRouter forces "summarized" while direct calls do not. Record it or
  -- you persist EMPTY thinking fields for exactly the models you most want to watch.
  thinking_config   jsonb,
  sampling_params   jsonb,                   -- what survived stripping, verbatim
  stripped_params   text[] NOT NULL DEFAULT '{}',
  prompt_template_sha text NOT NULL,
  price_id          bigint,                  -- the exact price row usd_cost was computed with
  response_fingerprint text,                 -- §10 attribute a score shift to a model change
  stop_reason       text,
  -- §7 Door 5: raw traces only on open weights; summaries are the expensive weakly
  -- informative middle; opaque blobs are NOT stored unless actually round-tripped.
  cot_tier_seen     cot_tier,
  reasoning_text    text,
  error_class       text,                    -- §10 taxonomy (see harness/outcome.py)
  PRIMARY KEY (id, started_at)
) PARTITION BY RANGE (started_at);

CREATE INDEX ON attempt (endpoint_id, test_case_id, started_at);
CREATE INDEX ON attempt (run_id);
CREATE INDEX ON attempt USING brin (started_at);
CREATE INDEX ON attempt (outcome) WHERE outcome <> 'scored';
