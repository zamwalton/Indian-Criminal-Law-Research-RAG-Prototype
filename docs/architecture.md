# RAG Architecture

The application, source pipeline, PostgreSQL database, embedding model, and optional language model run locally. No AWS, Databricks, Docker, hosted database, or paid model API is needed.

```text
Reviewed PDFs + data/manifest.csv
                 |
                 v
        python -m src.pipeline
                 |
      bronze -> silver -> gold JSONL
                 |
                 v
       PostgreSQL + pgvector
                 |
        shared RetrievalService
           /              \
   Streamlit app         Evaluator
        |                    |
 evidence + optional     labeled retrieval
 Ollama answer/check     and gate metrics
           \              /
            local query_logs
```

## Ingestion and indexing

- Bronze preserves source metadata, raw extracted text, hashes, and parsing outcomes.
- PDF extraction works page by page and uses text positions to filter short marginal section labels when the PDF has a side-heading column. It removes the Gazette running header and flags glyphs it could not map. Verify warnings against the official source; extractor and normalizer versions invalidate cached text after these rules change.
- Silver stores normalized text while retaining provenance and legal metadata.
- Gold splits statutes by section and judgments into retrievable passages.
- `data/processed/pipeline_quality_report.json` reports extraction, chunking, and validation issues. Do not index a failed build.
- PostgreSQL stores passage vectors and full-text indexes. `src/index_pgvector.py` reuses vectors for unchanged passages and removes stale passages.

## Shared retrieval path

The Streamlit app and evaluator both call `src/retrieval_service.py`; they do not implement separate retrieval or confidence-gate logic.

1. A scope check abstains when the requested material is not represented by the configured corpus.
2. Hybrid retrieval combines PostgreSQL vector and full-text rankings, with an explicit named-law filter when applicable. If a question names both an Act and section number, the matching section is placed first; the confidence gate still uses ordinary hybrid scores.
3. Explicit comparison queries can be expanded using `config/comparison_topic_sections.json`; for example, BNS theft, snatching, and robbery map to sections 303, 304, and 309. These reviewed mappings place each provision in the result set and expose missing topics. They do not change the calibrated confidence score, which is computed from ordinary retrieval results.
4. The confidence gate uses the calibrated hybrid threshold.
5. Accepted passages are displayed with source metadata and evidence markers. Without generation enabled, the app remains evidence-only. A comparison draft is withheld if one or more mapped topics have no passage in the corpus or do not fit in the requested result count.
6. Optional local Ollama generation receives retrieved passages and must return claims in a JSON Schema constrained response. For ordinary questions, each claim includes evidence IDs. For mapped comparisons, each claim names a topic and the app attaches that topic's passage marker. Invalid JSON, missing topics, or invalid evidence IDs cause the draft to be omitted.
7. An optional second Ollama request estimates claim support against cited passages. It does not establish current law or legal correctness.
8. Query text, filters, ranked passage IDs/scores, retriever, gate decision, latency, and displayed answer are written to PostgreSQL `query_logs`.

## Evaluation path

`eval/run_eval.py` reads the labeled `eval/questions.jsonl` and calls the same retrieval service as the app. Its section-hit metric requires every expected source/section pair for a question; it also reports average expected-section recall and a diagnostic for any-section hits. Failed section checks list which labels were missing. The threshold calibration uses the same complete-section requirement in its support proxy. The evaluator also reports source recall@k, MRR@k, abstain precision, and expected-abstention success. With `--check-groundedness`, accepted questions also receive an Ollama answer and a model-estimated claim-support check.

`eval/calibrate_gate.py` compares confidence thresholds on the labeled questions. `eval/check_regression.py` compares hybrid recall, MRR, and abstain precision with an explicitly recorded baseline and exits nonzero when a metric drops past the allowed tolerance. The regression command requires the same question set, gold corpus, and local PostgreSQL/pgvector service. These measurements test retrieval behavior; human review is still needed for labels, sources, citations, and legal answers.

## Runtime notes

- PostgreSQL is installed and run locally; Docker is not required.
- The first embedding run downloads the configured SentenceTransformers model. Later runs reuse the local model cache and stored vectors.
- Ollama is optional and local. The default answer model is `qwen3.5:4b` if installed.
- The project logs raw questions and answers locally. Do not enter private client facts.
- Hybrid is the supported application and evaluation mode. The low-level lexical and dense helpers remain internal implementation details and are not exposed as user-facing backends.
