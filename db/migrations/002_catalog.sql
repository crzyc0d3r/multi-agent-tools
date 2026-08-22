-- 002 · catalog: providers, models, endpoints, prices, capabilities
-- The unit of everything downstream is the ENDPOINT, never the model id (§3).
-- "The same open-weight model ID served at different quantization levels by
--  different hosts is, empirically, a different model."

CREATE TABLE provider (
  id            bigserial PRIMARY KEY,
  slug          text NOT NULL UNIQUE,        -- 'anthropic', 'openrouter', 'groq'
  kind          text NOT NULL CHECK (kind IN ('first_party','gateway','host')),
  base_url      text,
  -- §10 legal: every added provider is an added subprocessor.
  dpa_signed    bool NOT NULL DEFAULT false,
  data_region   text,
  -- §12: which surfaces does this provider still ANSWER on? xAI deprecated
  -- /v1/chat/completions in favour of /v1/responses. This is probe output,
  -- not configuration, and is refreshed by probes/compat.py.
  live_surfaces text[] NOT NULL DEFAULT '{}',
  notes         text,
  created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE model_family (
  id       bigserial PRIMARY KEY,
  slug     text NOT NULL UNIQUE,             -- 'claude', 'gpt', 'qwen'
  vendor   text NOT NULL,
  -- §3 hierarchical shrinkage shrinks toward THIS. Not decoration.
  tier     text NOT NULL CHECK (tier IN ('frontier','high','mid','cheap','fast'))
);

CREATE TABLE model (
  id             bigserial PRIMARY KEY,
  family_id      bigint NOT NULL REFERENCES model_family(id),
  slug           text NOT NULL UNIQUE,       -- canonical: 'claude-opus-5'
  parent_slug    text,                       -- lineage edge; §6 recursive CTE w/ CYCLE
  -- §10: Anthropic's dateless ids from 4.6 on are PINNED SNAPSHOTS, others ship
  -- silent updates behind a stable alias. Which one this is changes the drift design.
  id_stability   text NOT NULL DEFAULT 'unknown'
                 CHECK (id_stability IN ('pinned_snapshot','moving_alias','unknown')),
  open_weights   bool NOT NULL DEFAULT false,
  released_at    date,
  knowledge_cutoff date,
  -- §9 Door 5: Covered Models (Fable 5, Mythos 5) mandate 30-day retention and
  -- CANNOT use ZDR. A non-conforming org gets 400 invalid_request_error.
  covered_model  bool NOT NULL DEFAULT false
);
CREATE INDEX ON model (family_id);
CREATE INDEX ON model (parent_slug);

-- The routing unit. (model, provider, endpoint, quantization).
CREATE TABLE endpoint (
  id             bigserial PRIMARY KEY,
  model_id       bigint NOT NULL REFERENCES model(id),
  provider_id    bigint NOT NULL REFERENCES provider(id),
  provider_model_id text NOT NULL,           -- the id to actually send upstream
  api_path       text NOT NULL,              -- '/v1/chat/completions', '/v1/messages'
  wire           wire_format NOT NULL,
  lane           lane NOT NULL,
  quantization   text NOT NULL DEFAULT 'unknown',  -- 'fp8','bf16','q4_k_m','unknown'

  ctx_in         int  NOT NULL,
  max_out        int,
  -- 36 supports_* flags collapse into the ones the hard filter actually reads.
  cap_tools      bool NOT NULL DEFAULT false,
  cap_parallel_tools bool NOT NULL DEFAULT false,
  cap_json       bool NOT NULL DEFAULT false,
  cap_strict_schema bool NOT NULL DEFAULT false,
  cap_vision     bool NOT NULL DEFAULT false,
  cap_audio      bool NOT NULL DEFAULT false,
  cap_pdf        bool NOT NULL DEFAULT false,
  cap_streaming  bool NOT NULL DEFAULT true,
  cap_batch      bool NOT NULL DEFAULT false,
  cap_cache      bool NOT NULL DEFAULT false,
  -- §4 "there is no deterministic eval available anymore": temperature/top_p/top_k
  -- 400 on Claude 4.7+. A router normalizing OpenAI->Anthropic MUST strip them.
  cap_temperature bool NOT NULL DEFAULT true,
  cap_top_p      bool NOT NULL DEFAULT true,
  cap_reasoning_effort bool NOT NULL DEFAULT false,
  cap_reasoning_budget bool NOT NULL DEFAULT false,
  supported_params text[] NOT NULL DEFAULT '{}',

  zdr            bool NOT NULL DEFAULT false,
  no_training    bool NOT NULL DEFAULT false,
  -- §7: what this endpoint returns when asked for reasoning. Governs Door 5 storage.
  cot            cot_tier NOT NULL DEFAULT 'none',

  -- §7 endpoint state machine; read by the router's hard filter (circuit check).
  state          endpoint_state NOT NULL DEFAULT 'stable',
  circuit        text NOT NULL DEFAULT 'closed' CHECK (circuit IN ('closed','half_open','open')),
  drift_velocity numeric,
  last_stable_at timestamptz,
  -- §10 failover graph: failing opus-4.8 -> opus-4.7 lands in the SAME rate-limit
  -- bucket and is useless under load. Annotate identity, don't infer it.
  ratelimit_bucket text,

  -- §10 differential fidelity: did Lane A lose something vs Lane B? Measured, not assumed.
  norm_loss      bool,
  enabled        bool NOT NULL DEFAULT true,
  first_seen_at  timestamptz NOT NULL DEFAULT now(),
  last_seen_at   timestamptz NOT NULL DEFAULT now(),
  UNIQUE (provider_id, provider_model_id, api_path, quantization)
);
CREATE INDEX ON endpoint (model_id);
CREATE INDEX ON endpoint (enabled, circuit);

-- Prices are versioned, never updated in place: a stale price loses money
-- silently and can INVERT a cost ranking with no error anywhere (§10).
-- effective_to IS NULL == currently live.
CREATE TABLE price (
  id             bigserial PRIMARY KEY,
  endpoint_id    bigint NOT NULL REFERENCES endpoint(id),
  usd_in         numeric(14,10) NOT NULL,     -- per token, not per million
  usd_out        numeric(14,10) NOT NULL,
  usd_cache_read numeric(14,10),
  usd_cache_write numeric(14,10),
  usd_reasoning  numeric(14,10),              -- NULL == billed as output
  batch_discount numeric NOT NULL DEFAULT 0.5 CHECK (batch_discount > 0 AND batch_discount <= 1),
  -- The four non-flat shapes (§5 "cost is a function"). Wire shape verified live
  -- against OpenRouter 2026-08-21: [{utc_start,utc_end,...}] and [{min_prompt_tokens,...}].
  overrides      jsonb NOT NULL DEFAULT '[]'::jsonb,
  -- §10 three clocks: a price change needs TWO-SOURCE AGREEMENT before it takes
  -- routing effect. Until then it is recorded but not effective.
  sources        text[] NOT NULL,
  confirmed      bool NOT NULL DEFAULT false,
  effective_from timestamptz NOT NULL DEFAULT now(),
  effective_to   timestamptz,
  expires_at     date                          -- e.g. Gemini intro rates 2026-12-31
);
CREATE UNIQUE INDEX price_one_live_per_endpoint
  ON price (endpoint_id) WHERE effective_to IS NULL;
CREATE INDEX ON price (endpoint_id, effective_from DESC);

-- Raw catalog ingests, kept verbatim. Two-source agreement is computed from these,
-- and re-deriving the catalog never requires re-polling.
CREATE TABLE catalog_snapshot (
  id          bigserial PRIMARY KEY,
  source      text NOT NULL,                 -- 'openrouter','vercel','anthropic','openai','litellm_registry'
  fetched_at  timestamptz NOT NULL DEFAULT now(),
  http_status int,
  payload     jsonb NOT NULL,
  payload_sha text NOT NULL
);
CREATE INDEX ON catalog_snapshot (source, fetched_at DESC);
