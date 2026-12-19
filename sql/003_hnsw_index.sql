-- added 2026-12-19 (design.md §9.3 step 2b): HNSW indexes for the exact-vs-HNSW experiment.
-- One partial index per searchable strategy, as a real deployment would have one index for
-- its one chunking. Chunk IDs are '<strategy>-NNNNNN', so the strategy is in the ID and no
-- join is needed. Exact search (dense.search: exact) is written so it never uses them.
-- Build parameters match config.yaml dense.hnsw (pgvector defaults): m 16, ef_construction 64.
-- Apply once, after the embeddings exist (from PowerShell; Git Bash rewrites the path):
--   docker compose exec -T db psql -U securebot -d securebot -f /docker-entrypoint-initdb.d/003_hnsw_index.sql
CREATE INDEX IF NOT EXISTS chunk_embeddings_hnsw_fixed ON chunk_embeddings
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
  WHERE model = 'BAAI/bge-base-en-v1.5' AND NOT with_prefix AND chunk_id LIKE 'fixed-%';
CREATE INDEX IF NOT EXISTS chunk_embeddings_hnsw_overlap ON chunk_embeddings
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
  WHERE model = 'BAAI/bge-base-en-v1.5' AND NOT with_prefix AND chunk_id LIKE 'overlap-%';
CREATE INDEX IF NOT EXISTS chunk_embeddings_hnsw_structure ON chunk_embeddings
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
  WHERE model = 'BAAI/bge-base-en-v1.5' AND NOT with_prefix AND chunk_id LIKE 'structure-%';
CREATE INDEX IF NOT EXISTS chunk_embeddings_hnsw_hier_child ON chunk_embeddings
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
  WHERE model = 'BAAI/bge-base-en-v1.5' AND NOT with_prefix AND chunk_id LIKE 'hier_child-%';
