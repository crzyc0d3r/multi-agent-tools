-- 009 · seed: task types, the static tier table, the day-one policy
-- §4: a task type earns a slot only if you actually send that shape of request.
-- Public benchmarks live in the `calibration` split and NEVER drive routing.

INSERT INTO task_type (id, grader_kind, verifiable, description) VALUES
  ('code_gen',          'executable',   true,  'run unit tests in a sandbox -- binary and uncheatable'),
  ('code_review',       'programmatic', false, 'seeded-bug recall + false-positive rate'),
  ('sql',               'executable',   true,  'execute against golden resultset'),
  ('structured_extract','executable',   true,  'JSON-schema validate + field F1'),
  ('long_summarize',    'judge',        false, 'needle recall + judge on faithfulness'),
  ('tool_loop',         'programmatic', true,  'reached goal state in <= N calls'),
  ('classify_route',    'programmatic', true,  'exact label match -- the cheap-tier qualifier'),
  ('latency_chat',      'judge',        false, 'pairwise judge + hard p95 gate'),
  ('general',           'programmatic', false, 'classifier fail-open default (§5 stage 1)')
ON CONFLICT (id) DO NOTHING;

-- §5 cold start. This is the PRIMARY path; the index only OVERRIDES a cell once
-- n_scored clears policy.min_n. With an empty index the router still routes sanely.
INSERT INTO static_tier (task_type_id, tier, utility) VALUES
  ('code_gen','frontier',0.92), ('code_gen','high',0.88), ('code_gen','mid',0.74), ('code_gen','cheap',0.55), ('code_gen','fast',0.50),
  ('code_review','frontier',0.90), ('code_review','high',0.86), ('code_review','mid',0.72), ('code_review','cheap',0.54), ('code_review','fast',0.48),
  ('sql','frontier',0.90), ('sql','high',0.87), ('sql','mid',0.80), ('sql','cheap',0.68), ('sql','fast',0.64),
  ('structured_extract','frontier',0.93), ('structured_extract','high',0.92), ('structured_extract','mid',0.88), ('structured_extract','cheap',0.82), ('structured_extract','fast',0.80),
  ('long_summarize','frontier',0.90), ('long_summarize','high',0.86), ('long_summarize','mid',0.76), ('long_summarize','cheap',0.62), ('long_summarize','fast',0.58),
  ('tool_loop','frontier',0.88), ('tool_loop','high',0.84), ('tool_loop','mid',0.66), ('tool_loop','cheap',0.44), ('tool_loop','fast',0.40),
  ('classify_route','frontier',0.94), ('classify_route','high',0.93), ('classify_route','mid',0.91), ('classify_route','cheap',0.88), ('classify_route','fast',0.87),
  ('latency_chat','frontier',0.88), ('latency_chat','high',0.86), ('latency_chat','mid',0.82), ('latency_chat','cheap',0.76), ('latency_chat','fast',0.78),
  ('general','frontier',0.90), ('general','high',0.86), ('general','mid',0.78), ('general','cheap',0.66), ('general','fast',0.63)
ON CONFLICT DO NOTHING;

-- Weights are per auto-mode. Scoring uses z-scores, so these are comparable across
-- axes; a raw weighted sum on native units lets cost dominate everything (§5).
INSERT INTO policy (version, weights, min_conf, min_n, cascade, floors, live) VALUES
  ('v1', '{
     "auto":          {"quality":1.00,"cost":0.55,"latency":0.20,"risk":0.60},
     "auto:cheap":    {"quality":0.60,"cost":1.30,"latency":0.20,"risk":0.60},
     "auto:quality":  {"quality":1.60,"cost":0.15,"latency":0.10,"risk":0.80},
     "auto:fast":     {"quality":0.80,"cost":0.30,"latency":1.40,"risk":0.60}
   }'::jsonb, 0.55, 30, false,
   '{"code_gen":0.70,"sql":0.75,"structured_extract":0.85,"tool_loop":0.70,"classify_route":0.85}'::jsonb,
   true)
ON CONFLICT (version) DO NOTHING;

INSERT INTO embed_config (id, model, dim, normalize) VALUES (1, 'local-minilm-384', 384, true)
ON CONFLICT (id) DO NOTHING;
