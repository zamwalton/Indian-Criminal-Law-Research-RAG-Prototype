# Indian Criminal Law Research RAG Prototype

A local educational prototype that builds a searchable corpus from reviewed Indian criminal-law source files. It shows retrieved passages with their source metadata and can optionally draft an answer with a local Ollama model. It is not legal advice and does not establish whether a source remains current or good law.

## Architecture and cost

The core project runs on your computer and requires no cloud service, hosted database, or paid model API.

Reviewed PDFs and the manifest go through the local Python pipeline, which writes bronze, silver, and gold JSONL files. PostgreSQL with pgvector stores passage vectors and full-text indexes. The app uses hybrid retrieval by default. Ollama answer generation is optional; evidence-only mode works without an LLM.

Source PDFs and generated data are intentionally excluded from Git. A new checkout needs reviewed source files under data/raw and matching rows in data/manifest.csv.

## Local setup

Use Python 3.10 or later. Install the pipeline and hybrid-retrieval dependencies:

    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-pgvector.txt

PostgreSQL must be installed and running locally. The default connection is postgresql://lawrag:lawrag-local@127.0.0.1:5432/lawrag. If your local role or password differs, set PGVECTOR_DSN in PowerShell before running the database commands:

    $env:PGVECTOR_DSN = "postgresql://lawrag:YOUR_PASSWORD@127.0.0.1:5432/lawrag"

Do not put your real password in a tracked file.

## Run the local pipeline

1. Put reviewed, text-readable PDFs in data/raw.
2. Check that data/manifest.csv has a row for each file. Keep source IDs, official title, source URL, version, and source_file accurate.
3. Build the local JSONL stages:

    python -m src.pipeline

The pipeline writes data/processed/bronze_documents.jsonl, silver_documents.jsonl, gold_chunks.jsonl, and a quality report at data/processed/pipeline_quality_report.json. It hashes each source and reuses unchanged extraction, normalization, and chunking results. Empty-text PDF pages are warnings; extraction failures, empty sources, and duplicate passages fail the build and keep the previous stage files intact. Review the quality report before indexing.

## Build or refresh hybrid search

Run these commands once for a new local database, and again after changing source files or the gold corpus:

    python -m src.migrate_postgres
    python -m src.index_pgvector

The migration creates or updates the local PostgreSQL schema and pgvector extension. The re-embedding command is `python -m src.index_pgvector`: it loads or refreshes vectors and full-text data from gold_chunks.jsonl, reuses saved vectors, and embeds only chunks with changed passage text, heading, chunking version, or embedding model. It also removes passages and documents deleted from the current corpus. Its output reports how many chunks were embedded and reused. Run this command again after rebuilding the pipeline or changing the embedding model. Docker is not needed when using your installed PostgreSQL service.

If only application code or evaluation questions changed, you do not need to rerun the source pipeline or rebuild the index.

## Start the app

    streamlit run src/app.py

By default the app uses hybrid PostgreSQL vector and full-text retrieval and shows evidence without an LLM draft. To use answer generation, install and start Ollama separately, pull a local model, and select it in the app. The model is optional and its response is not automatically treated as legally correct.

The scope check abstains on recognized IPC/CrPC questions, case-law requests when no judgments are indexed, and amendment or notification requests when the corresponding source is absent. Scope checks and confidence thresholds are corpus safeguards, not legal validation.

## Evaluate retrieval and calibrate the gate

Run the labeled retrieval evaluation:

    python eval/run_eval.py --retrieval-mode hybrid

The current 30-question benchmark reports recall@k 1.0, section_hit@k 1.0, and expected-abstention success 1.0. It is a retrieval-only evaluation; it does not verify legal answer correctness or citation support.

Preview the confidence-gate calibration:

    python eval/calibrate_gate.py --retrieval-mode hybrid

The saved hybrid calibration uses threshold 0.5. It was selected on the 30-question set with an expected-source/section support proxy of 1.0, abstain precision 1.0, and coverage about 0.53. This proxy is not legal answer precision. To regenerate the config after changing the question set, first inspect the dry-run report, then run:

    python eval/calibrate_gate.py --retrieval-mode hybrid --write-config

The calibration file is config/confidence_thresholds.json and records the question-set hash and metrics. Human review is required for question labels, citations, and legal conclusions.

## Source and version rules

- Prefer official India Code, e-Gazette, and court sources.
- Preserve the original file, source URL, checksum, retrieval date, source version, and parse warnings.
- Keep statutes distinct from judgments. Tag judgments by the law they interpret, especially where they concern IPC, CrPC, or the Indian Evidence Act.
- Check commencement, amendments, and later cases against official sources on each corpus refresh.
- Do not include commercial headnotes or third-party annotations in the source corpus.
- Do not put real client facts or private case files in this demo.
