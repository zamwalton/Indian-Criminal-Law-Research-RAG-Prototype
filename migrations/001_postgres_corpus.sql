CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    source_document_id text PRIMARY KEY,
    document_type text NOT NULL DEFAULT 'unknown',
    official_title text NOT NULL DEFAULT '',
    act_number text NOT NULL DEFAULT '',
    neutral_citation text NOT NULL DEFAULT '',
    decision_date date,
    effective_from date,
    effective_to date,
    source_url text NOT NULL DEFAULT '',
    source_hash text,
    law_interpreted text NOT NULL DEFAULT '',
    jurisdiction text NOT NULL DEFAULT '',
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id text PRIMARY KEY,
    source_document_id text NOT NULL REFERENCES documents(source_document_id) ON DELETE CASCADE,
    text text NOT NULL,
    heading text NOT NULL DEFAULT '',
    embedding vector(384) NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('simple', coalesce(heading, '')), 'A') ||
        setweight(to_tsvector('simple', coalesce(text, '')), 'B')
    ) STORED,
    law_name text NOT NULL DEFAULT '',
    section text NOT NULL DEFAULT '',
    jurisdiction text NOT NULL DEFAULT '',
    effective_date date,
    source_hash text,
    chunking_version text NOT NULL DEFAULT 'unknown',
    embedding_model text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS corpus_index_state (
    index_name text PRIMARY KEY,
    corpus_sha256 text NOT NULL,
    embedding_model text NOT NULL,
    chunk_count integer NOT NULL,
    source_document_ids text[] NOT NULL DEFAULT '{}',
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_search_vector_gin_idx ON chunks USING gin (search_vector);
CREATE INDEX IF NOT EXISTS chunks_source_document_id_idx ON chunks (source_document_id);
CREATE INDEX IF NOT EXISTS chunks_law_name_idx ON chunks (law_name);
CREATE INDEX IF NOT EXISTS chunks_section_idx ON chunks (section);
CREATE INDEX IF NOT EXISTS chunks_jurisdiction_idx ON chunks (jurisdiction);
CREATE INDEX IF NOT EXISTS chunks_effective_date_idx ON chunks (effective_date);
CREATE INDEX IF NOT EXISTS chunks_source_hash_idx ON chunks (source_hash);
CREATE INDEX IF NOT EXISTS chunks_chunking_version_idx ON chunks (chunking_version);
CREATE INDEX IF NOT EXISTS chunks_embedding_model_idx ON chunks (embedding_model);
CREATE INDEX IF NOT EXISTS documents_document_type_idx ON documents (document_type);
CREATE INDEX IF NOT EXISTS documents_jurisdiction_idx ON documents (jurisdiction);
CREATE INDEX IF NOT EXISTS documents_effective_from_idx ON documents (effective_from);
CREATE INDEX IF NOT EXISTS documents_decision_date_idx ON documents (decision_date);
CREATE INDEX IF NOT EXISTS documents_source_hash_idx ON documents (source_hash);
