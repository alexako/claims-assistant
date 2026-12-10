-- Idempotent: safe to run on every `make db-init`.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    claim_id        TEXT        NOT NULL,   -- e.g. C-1003; the metadata filter in M3
    doc_type        TEXT        NOT NULL,   -- fnol | adjuster_notes | police_report | repair_estimate | policy
    source_file     TEXT        NOT NULL,   -- path relative to data/, used for citations
    chunk_index     INT         NOT NULL,   -- position within source_file
    content         TEXT        NOT NULL,
    embedding       vector(384) NOT NULL,   -- dim is tied to the embedding model; see DECISIONS.md
    embedding_model TEXT        NOT NULL,   -- provenance: never compare vectors across models
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_file, chunk_index, embedding_model)  -- makes re-ingest an upsert, not a dupe
);

CREATE INDEX IF NOT EXISTS chunks_claim_id_idx ON chunks (claim_id);
-- No HNSW/IVFFlat index on purpose: at ~hundreds of rows an exact scan is faster
-- and has perfect recall. Revisit past ~50k chunks.
