-- The relevance judge's cache and the source of the pooled relevant sections (design.md §5, §9.2).
-- Runs on a fresh database's first start (after 001); apply it once to an existing one:
--   docker compose exec -T db psql -U securebot -d securebot -f /docker-entrypoint-initdb.d/002_relevance_labels.sql
CREATE TABLE IF NOT EXISTS relevance_labels (
  question_id     TEXT NOT NULL,           -- 'd001', 't037'
  chunk_hash      TEXT NOT NULL,           -- sha256 of the chunk text
  prompt_version  TEXT NOT NULL,           -- 'relevance_judge_v1'
  model           TEXT NOT NULL,           -- models.judge
  relevant        BOOLEAN NOT NULL,
  created_at      TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (question_id, chunk_hash, prompt_version, model)
);
