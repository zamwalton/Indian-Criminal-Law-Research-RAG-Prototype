CREATE TABLE IF NOT EXISTS query_logs (
    query_log_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    query_origin text NOT NULL DEFAULT 'app',
    query_text text NOT NULL,
    filters jsonb NOT NULL DEFAULT '{}'::jsonb,
    retrieved_chunk_ids text[] NOT NULL DEFAULT '{}',
    retrieval_scores jsonb NOT NULL DEFAULT '[]'::jsonb,
    retriever_used text NOT NULL,
    gate_decision text NOT NULL CHECK (gate_decision IN ('accept', 'abstain')),
    gate_threshold double precision NOT NULL,
    retrieval_latency_ms double precision NOT NULL CHECK (retrieval_latency_ms >= 0),
    answer_text text,
    answer_generated boolean NOT NULL DEFAULT false,
    answer_model text,
    answer_latency_ms double precision,
    groundedness jsonb,
    answer_warning text
);

CREATE INDEX IF NOT EXISTS query_logs_created_at_idx ON query_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS query_logs_retriever_gate_idx ON query_logs (retriever_used, gate_decision);
