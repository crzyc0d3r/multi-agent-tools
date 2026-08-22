-- 000 · the migration ledger.
--
-- CREATE TYPE has no IF NOT EXISTS, so a re-run of 001 fails with
-- 'type "lane" already exists' and takes the whole stack down with it -- every
-- service that depends on migrate completing refuses to start. Making each
-- statement individually idempotent is the fragile version of this: it silently
-- drifts the moment someone adds a statement without the guard.
--
-- A ledger instead: each file applies exactly once, inside a transaction, and
-- the runner skips what is already recorded.
CREATE TABLE IF NOT EXISTS schema_migration (
  filename    text PRIMARY KEY,
  applied_at  timestamptz NOT NULL DEFAULT now(),
  sha256      text NOT NULL
);
