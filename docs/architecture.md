# RAG Architecture

The project uses one local path from source files to searchable passages.

    Reviewed PDFs + data/manifest.csv
                  |
                  v
        python -m src.pipeline
                  |
                  v
      bronze -> silver -> gold JSONL
                  |
                  v
     PostgreSQL + pgvector index
                  |
                  v
     Local Streamlit research app
                  |
                  v
      Evidence or optional Ollama draft

## Pipeline stages

- Bronze preserves source metadata, raw extracted text, hashes, and parsing outcomes.
- Silver stores normalized text while retaining provenance and legal metadata.
- Gold splits statutes by section and judgments into retrievable passages.
- PostgreSQL stores passage vectors and generated full-text indexes. The app combines vector and full-text rankings with reciprocal rank fusion.

## Query path

1. The app checks whether the question asks for material absent from the indexed corpus.
2. Hybrid retrieval searches PostgreSQL vectors and full text, applying a named-law filter when one is explicit.
3. The confidence gate uses the threshold for the selected retrieval backend.
4. Accepted evidence is shown directly. If local generation is enabled, Ollama receives the retrieved passages and the app checks the draft for evidence markers before displaying it.
5. If scope or confidence checks fail, the app abstains and explains the limitation.

## Evaluation path

The evaluator uses eval/questions.jsonl, the local gold passages, and the selected retrieval backend. It reports source recall, section hit rate, and expected-abstention success. The calibration script sweeps confidence thresholds and records support proxy, abstain precision, and coverage. Neither tool establishes legal answer correctness or current-law status.

## Runtime notes

- PostgreSQL is installed and run locally; Docker is not required.
- The first embedding run downloads the configured SentenceTransformers model. Later runs reuse the local model cache.
- pgvector indexing reuses stored vectors when the corpus fingerprint is unchanged.
- Ollama is optional and local. No hosted LLM endpoint is used.
- Legacy embeddings and lexical modes are development comparisons; hybrid is the primary app and evaluator mode.
