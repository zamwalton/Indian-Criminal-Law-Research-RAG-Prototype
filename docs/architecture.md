# System architecture and learning guide

This guide follows one research question through the project, from official PDF to displayed answer. The system is a local educational prototype. It searches only the reviewed documents you add to its corpus and does not establish current law or legal correctness.

## End-to-end architecture

```text
Official PDFs + data/manifest.csv
          |
          v
  src.pipeline (extract, normalize, chunk, quality checks)
          |
          +--> bronze_documents.jsonl
          +--> silver_documents.jsonl
          +--> gold_chunks.jsonl
                         |
                         v
          src.index_pgvector (embed and upsert)
                         |
                         v
          PostgreSQL + pgvector + full-text search
                         |
                         v
             src.retrieval_service
              /                 \
     Streamlit app             Evaluator
          |                         |
          +--> provenance, gate, shared query logs
          |
          +--> answer.py
                |-- BNSS §35: source-built structured summary
                |-- comparison: source-extractive mapped sections
                |-- other questions: evidence-only or optional Ollama draft
                +-- optional Ollama claim-support estimate
```

PostgreSQL and the embedding model run locally. Docker, AWS, Databricks, hosted vector databases, and paid model APIs are not part of the required path. Ollama is optional. On first indexing, the sentence-transformer model is downloaded and passages are embedded; later indexing reuses vectors for unchanged passages.

## Follow one question through the code

1. `src/app.py` reads `data/processed/gold_chunks.jsonl`, creates a cached `RetrievalService`, and accepts a question.
2. `src/retrieval_service.py` applies corpus scope and source filters, invokes the selected retriever, ranks results, applies the confidence gate, and logs the retrieval.
3. `src/hybrid_retrieval.py` asks PostgreSQL for dense-vector and full-text candidates, then combines ranks with reciprocal rank fusion. `src/section_retrieval.py` handles explicitly named Act sections. `src/comparison_retrieval.py` recognizes reviewed comparison topics and resolves their mapped sections from `config/comparison_topic_sections.json`.
4. The app displays the gate outcome, answer, evidence passages, source metadata, and official-source links. Evidence remains available when a draft is omitted.
5. `src/retrieval_service.py` sends accepted evidence to `src/answer.py` when answer generation is selected. The evaluator uses this same service rather than maintaining a second retrieval implementation.

### BNSS §35 special answer path

When BNSS section 35 is among the retrieved evidence and the question is about arrest, warrants, seven-year thresholds, or notice, `src/answer.py` uses that full passage as its sole evidence item and builds a fixed five-part summary directly from the statute. This path does not wait for Ollama. It summarizes:

- Other arrest grounds in §35(1)(a) and (d)–(j).
- The reason-to-believe, necessity, and written-reason conditions in §35(1)(b).
- The separate over-seven-years/death ground in §35(1)(c).
- The prior-permission safeguard in §35(7).
- The notice rule and consequences in §35(3)–(6).

Before displaying the summary, the code checks that the retrieved passage includes the clauses it needs. If required source text is absent or extraction differs, it fails closed with a warning and leaves the statutory passage for review. The `[E1]` marker refers to the single section passage used for that answer. This special case is not a general legal summarizer; other questions follow the normal generation setting.

### Other answer modes

- Evidence-only is the default: it displays passages without a generated legal conclusion.
- Mapped comparison answers are assembled from the mapped statute passages. The renderer extracts elements and punishment text and withholds a comparison if the required mapped content is missing.
- Optional Ollama generation is local. For ordinary questions, the model must return structured claims with evidence IDs; the app validates the IDs and adds evidence markers. A second optional request can estimate whether cited text supports each claim. That estimate is not legal verification.

## Data stages and provenance

`data/manifest.csv` is the reviewed source inventory. It maps source IDs and legal metadata to local PDF paths. The ingestion pipeline writes three JSON Lines stages under `data/processed/`:

| Stage | Meaning |
|---|---|
| Bronze | Extracted source text, source metadata, hashes, and parsing outcomes. |
| Silver | Normalized text with source provenance retained. |
| Gold | Searchable, source-linked legal passages with section/chunk metadata. |

`data/processed/pipeline_quality_report.json` is the pipeline gate. Do not index when its status is failed, `outputs_published` is false, or errors remain. Investigate warnings and compare affected text with the official PDF. The pipeline caches source extraction and chunking; version changes invalidate affected cache stages.

The indexer stores documents, chunks, vectors, hashes, and searchable text in PostgreSQL. It reuses unchanged vectors and removes stale chunks. The database schema is created by ordered SQL files in `migrations/`, applied by `python -m src.migrate_postgres`.

## Retrieval and confidence gate

Hybrid retrieval combines vector similarity and PostgreSQL full-text rankings. The retrieval service also handles explicit source filters, out-of-corpus requests, explicit section lookups, comparison maps, and the confidence gate configured in `config/confidence_thresholds.json`. An explicit section lookup can place the exact section first, while ordinary ranked results still inform the gate. The app and evaluator share this logic.

The gate means “the configured retrieval score crossed the prototype threshold,” not “the answer is legally correct.” Retrieval scores are not probabilities. A high score can still retrieve incomplete or wrong material; a low score can abstain despite relevant material being present.

## Evaluation and tests

`eval/questions.jsonl` stores reviewed questions with expected source IDs, expected section numbers, and expected abstention labels. `eval/run_eval.py` calls the shared service and reports source recall, MRR, strict complete-section hit, expected-section recall, abstention metrics, and optional local-model groundedness estimates. The labels and corpus must be reviewed; perfect scores on a small test set do not guarantee general performance.

`eval/calibrate_gate.py` sweeps confidence thresholds against labeled questions. `eval/check_regression.py` compares a current run with `config/regression_baseline.json`. Refresh a baseline only after reviewing changes to the question set or labels.

Run the offline tests with:

```powershell
python -m unittest discover -s tests -v
```

Tests cover pipeline behavior, retrieval routing and metrics, database storage helpers, groundedness parsing, and the BNSS §35 summary validator/source completeness behavior. They do not replace live review of the PDF, PostgreSQL installation, Ollama behavior, or legal correctness.

## Privacy and safety

Hybrid app and evaluator questions, retrieved chunk IDs/scores, gate outcomes, latency, displayed answer, and optional groundedness result are recorded in the local PostgreSQL `query_logs` table. Do not enter client names, confidential facts, or sensitive personal data. Logs can be inspected or cleared using the SQL examples in the README.

Always check official current sources for commencement, amendments, notifications, savings clauses, and later judgments. A judgment may concern an earlier code. The prototype is for research and learning, not legal advice or case decisions.
