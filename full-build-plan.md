# Local Build Plan: Indian Criminal Law Research RAG

## Goal

Run a free, local research prototype over a small, manually reviewed corpus of Indian criminal-law sources. The app retrieves passages, shows provenance, and abstains when the requested material is missing or confidence is insufficient. It is not legal advice and does not decide whether an authority remains good law.

## Architecture

    Official source PDFs
           |
           v
    data/raw + data/manifest.csv
           |
           v
    Local Python pipeline
    bronze -> silver -> gold JSONL
           |
           v
    PostgreSQL + pgvector
           |
           v
    Local Streamlit app with hybrid retrieval
           |
           +---- optional local Ollama model

The core workflow has no cloud, hosted database, hosted embedding API, or hosted LLM dependency.

## Current implementation status

- Local ingestion and text normalization: implemented in src/pipeline.py.
- Provenance-preserving gold chunk export: implemented.
- PostgreSQL/pgvector migration and hybrid search: implemented.
- Streamlit evidence viewer and optional Ollama drafting: implemented.
- Retrieval evaluation and confidence-gate calibration: implemented.
- Hybrid retrieval and the shared app/evaluator service are implemented.
- BNSS section 35 arrest answers use a source-built summary with clause-completeness checks; they do not depend on an LLM response.
- The hybrid confidence threshold is configured in config/confidence_thresholds.json. Re-evaluate and recalibrate when the corpus or reviewed question labels change.
- Human legal review of every answer and citation remains required.

For the detailed architecture, setup, run instructions, and code walkthrough, see README.md and docs/architecture.md. The plan below describes the lifecycle of the project; metrics printed by a previous run are historical and should not be treated as current guarantees.

## Build phases

### Phase 1 — Review sources

1. Use official statute, Gazette, and court sources.
2. Store reviewed source files under data/raw.
3. Maintain one manifest row per source in data/manifest.csv.
4. Record source URL, version, effective dates, checksum, rights status, and any parsing concerns.
5. Keep judgment metadata separate from statute metadata and mark which law each judgment interprets.

Exit check: every manifest row points to the intended local file and source metadata has been reviewed.

### Phase 2 — Run the local pipeline

Install the project dependencies and run:

    python -m src.pipeline

The pipeline writes bronze_documents.jsonl, silver_documents.jsonl, and gold_chunks.jsonl under data/processed. Inspect parse statuses, extracted text, section headings, and chunk boundaries.

Exit check: no unreviewed parse failures and the gold output contains the expected source and section records.

### Phase 3 — Build local hybrid retrieval

Start PostgreSQL, configure PGVECTOR_DSN if the default local connection does not match your setup, then run:

    python -m src.migrate_postgres
    python -m src.index_pgvector

Exit check: indexing completes and the app retrieves passages using both PostgreSQL vector and full-text search.

When source files or gold chunks change, rerun the pipeline and index command. Application or evaluation-only changes do not require rebuilding source data.

### Phase 4 — Evaluate scope and confidence

Use reviewed examples from in-scope, near-scope, and out-of-scope categories:

    python eval/run_eval.py --retrieval-mode hybrid
    python eval/calibrate_gate.py --retrieval-mode hybrid

Use the current labeled question set for evaluation. Do not copy old metric values into project status: rerun the evaluator against the current corpus and labels, inspect failures, and have a person review benchmark labels. Metrics assess retrieval behavior only.

After reviewing the dry-run report, write a new backend-specific threshold with:

    python eval/calibrate_gate.py --retrieval-mode hybrid --write-config

Exit check: all categories are labeled, selected metrics meet their targets, the question-set hash is recorded, and a human reviews the benchmark labels.

### Phase 5 — Review answers and citations

For each representative query, inspect the retrieved passage, official-source link, version date, and displayed answer. BNSS section 35 arrest summaries are built from retrieved source text; ordinary Ollama drafts remain model-generated. Check every displayed point against its source and check later amendments or cases separately.

Exit check: no unsupported legal conclusion is presented as verified. If local generation is unreliable, keep evidence-only mode.

### Phase 6 — Run and monitor the local app

Start the interface with:

    streamlit run src/app.py

PostgreSQL must be running and indexed. Ollama is optional. The shared retrieval service records each hybrid/pgvector query, filters, retrieved chunk IDs and scores, gate decision, latency, displayed answer, and optional groundedness result in the local `query_logs` table. Avoid private client details.

Evidence-marker validation remains enabled for generated drafts. The optional claim-support check asks local Ollama to assess whether each answer claim is supported by its cited passages; treat this only as a review signal. The evaluator reports recall@k, MRR, section hit, abstain precision, and expected-abstention success. Record a reviewed hybrid baseline with `python eval/run_eval.py --retrieval-mode hybrid --record-baseline`, then run `python eval/check_regression.py --tolerance 0.05` to detect regressions. This check needs the same reviewed question set, corpus, and local PostgreSQL/pgvector database.

## Routine commands

For a first setup, install requirements.txt, create the schema, and build the corpus/index. For later use, start PostgreSQL and launch Streamlit. Rerun src.pipeline and src.index_pgvector only after changing source files or the manifest.

## Cost boundary

Use local Python, local PostgreSQL, open-source packages, a locally cached embedding model, and optional local Ollama. No cloud resources or hosted model calls are required. Check package and model licenses before redistribution.
