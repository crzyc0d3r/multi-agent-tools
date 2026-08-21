-- 008 · partition management
-- Postgres creates NO partitions automatically, and an insert with no matching
-- partition is a HARD ERROR, not a silent fallthrough (§8 P0). So: pre-create, and
-- ship the roll-forward job in the same migration that creates the parent tables.

CREATE OR REPLACE FUNCTION ensure_month_partition(parent regclass, month date)
RETURNS text LANGUAGE plpgsql AS $fn$
DECLARE
  start_ts date := date_trunc('month', month)::date;
  end_ts   date := (date_trunc('month', month) + interval '1 month')::date;
  part     text := format('%s_p%s', parent::text, to_char(start_ts, 'YYYYMM'));
BEGIN
  IF to_regclass(part) IS NULL THEN
    EXECUTE format('CREATE TABLE %I PARTITION OF %s FOR VALUES FROM (%L) TO (%L)',
                   part, parent::text, start_ts, end_ts);
  END IF;
  RETURN part;
END;
$fn$;

-- Roll forward N months ahead of `now`. Called by the scheduler daily; running it
-- twice is a no-op. `months_ahead` is the safety margin against a missed run.
CREATE OR REPLACE FUNCTION roll_partitions(months_ahead int DEFAULT 3)
RETURNS TABLE (created text) LANGUAGE plpgsql AS $fn$
DECLARE
  p regclass;
  i int;
BEGIN
  FOREACH p IN ARRAY ARRAY['attempt'::regclass,'route_decision'::regclass,
                           'prod_outcome'::regclass,'probe_result'::regclass] LOOP
    FOR i IN -1..months_ahead LOOP
      created := ensure_month_partition(p, (date_trunc('month', now()) + (i || ' month')::interval)::date);
      RETURN NEXT;
    END LOOP;
  END LOOP;
END;
$fn$;

-- Pre-create through the next quarter so the stack is insertable the moment it is up.
SELECT roll_partitions(3);

-- A DEFAULT partition would turn "no matching partition" from a loud error into a
-- silent pile of misfiled rows that then blocks every future ATTACH. Deliberately absent.
