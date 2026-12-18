-- SecureBot schema (design.md §5). Runs once, on the container's first start.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE sheets (
  sheet_id      TEXT PRIMARY KEY,        -- 'Password_Storage_Cheat_Sheet'
  title         TEXT NOT NULL,
  url           TEXT NOT NULL,
  commit_sha    TEXT NOT NULL,
  word_count    INT,
  is_framework  BOOLEAN DEFAULT false
);

CREATE TABLE sections (
  section_id         TEXT PRIMARY KEY,   -- '<sheet_id>#<anchor>'
  sheet_id           TEXT REFERENCES sheets,
  parent_section_id  TEXT REFERENCES sections,
  level              SMALLINT,
  heading            TEXT NOT NULL,
  path               TEXT NOT NULL,      -- 'Password Storage › Argon2id'
  anchor             TEXT NOT NULL,
  start_char         INT, end_char INT
);

CREATE TABLE chunks (
  chunk_id         TEXT PRIMARY KEY,     -- 'C-000412'
  strategy         TEXT NOT NULL,        -- 'fixed' | 'overlap' | 'structure' | 'hier_child' | 'hier_parent'
  sheet_id         TEXT REFERENCES sheets,
  section_ids      TEXT[] NOT NULL,      -- sections holding >= 30% of the chunk
  parent_chunk_id  TEXT,                 -- hierarchical children only
  start_char       INT, end_char INT,
  token_count      INT,
  has_code         BOOLEAN,
  prefix           TEXT,                 -- 'Sheet › Section path'
  text             TEXT NOT NULL
);

CREATE TABLE chunk_embeddings (
  chunk_id     TEXT REFERENCES chunks,
  model        TEXT NOT NULL,
  with_prefix  BOOLEAN NOT NULL,
  embedding    VECTOR(768),              -- bge-base-en-v1.5
  PRIMARY KEY (chunk_id, model, with_prefix)
);

CREATE TABLE eval_runs (
  run_id        SERIAL PRIMARY KEY,
  git_sha       TEXT,
  dataset       TEXT,                    -- 'test' | 'dev'
  config        JSONB NOT NULL,
  metrics       JSONB NOT NULL,          -- aggregates + bootstrap CIs
  per_question  JSONB NOT NULL,
  created_at    TIMESTAMPTZ DEFAULT now()
);
