-- 007 · the classifier: labeled exemplars for local kNN (§5 stage 1)
-- ~5ms, zero tokens, no model call. If you classify with an LLM call you have added
-- a model call to every request and given back most of what you came for.

-- §12 test #5, settled at schema-design time rather than at migration-failure time:
-- pgvector HNSW caps at 2,000 dims for `vector` and 4,000 for `halfvec`. A 3072-dim
-- embedding CANNOT be HNSW-indexed as vector(3072). halfvec(3072) can.
CREATE TABLE exemplar (
  id            bigserial PRIMARY KEY,
  task_type_id  text NOT NULL REFERENCES task_type(id),
  difficulty    smallint NOT NULL CHECK (difficulty BETWEEN 1 AND 5),
  text          text NOT NULL,
  embedding     halfvec(3072) NOT NULL,
  embed_model   text NOT NULL,               -- exemplars and queries MUST share this
  embed_dim     smallint NOT NULL,
  source        text NOT NULL,               -- 'authored','harvest','routerbench'
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX exemplar_hnsw ON exemplar
  USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX ON exemplar (task_type_id, difficulty);

-- Mixing embedding models silently destroys kNN. One live model at a time, enforced.
CREATE TABLE embed_config (
  id            int PRIMARY KEY DEFAULT 1 CHECK (id = 1),
  model         text NOT NULL,
  dim           smallint NOT NULL CHECK (dim <= 4000),  -- halfvec HNSW ceiling
  normalize     bool NOT NULL DEFAULT true,
  updated_at    timestamptz NOT NULL DEFAULT now()
);
