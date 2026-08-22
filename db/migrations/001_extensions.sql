-- 001 · extensions and enums
-- Postgres 18 + pgvector 0.8.6. No TimescaleDB (Decision #6: TSL, not Apache 2).
-- No Apache AGE (§6: typed relational node/edge tables stay SQL/PGQ-ready for PG19).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS ltree;      -- §6 fallback for model lineage depth

-- Wire format a request/response was carried in. Lane is a FEASIBILITY property
-- (§2 lane contract), not a preference: it is checked in the hard filter.
CREATE TYPE lane AS ENUM ('normalized', 'passthrough');

-- §2 Option A was taken: two endpoints, one per wire format. A caller on
-- /v1/chat/completions can never be silently handed Anthropic-shaped bytes.
CREATE TYPE wire_format AS ENUM ('openai_chat', 'anthropic_messages');

-- §7 drift state machine. The router reads this via the hard filter's circuit check.
CREATE TYPE endpoint_state AS ENUM ('stable', 'watch', 'quarantined');

-- §7 reasoning-trace availability tier. Determines what may be stored at all (Door 5).
CREATE TYPE cot_tier AS ENUM ('raw', 'summary', 'opaque', 'none');
