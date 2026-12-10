# Indian Criminal Law Research Assistant

Educational prototype for searching a reviewed local corpus of Indian criminal-law sources. It shows source passages and can optionally draft an answer with a local Ollama model. It is not legal advice and cannot confirm that a law is current, complete, or binding.

## What the project does

1. Reads reviewed PDF files listed in `data/manifest.csv`.
2. Extracts and normalizes their text, then splits it into searchable legal passages.
3. Stores passages and vectors in local PostgreSQL with pgvector. Hybrid search combines vector similarity with PostgreSQL full-text search.
4. Applies corpus-scope and confidence checks before showing evidence. Explicit comparison questions can use a curated topic-to-section map to retrieve all mapped provisions together.
5. Shows the retrieved passages directly. BNSS §35 arrest questions use a checked, source-built five-part summary. For other questions, a local Ollama model can optionally return JSON Schema constrained claims and evidence IDs; the app validates the references and adds evidence markers before displaying a draft.
6. Optionally asks the local model to assess whether each answer claim is supported by its cited passage. This is only a review aid.
7. Saves questions, filters, retrieval results, gate decisions, latency, and displayed answers in a local PostgreSQL `query_logs` table.

The application and data pipeline run locally. AWS, Databricks, Docker, and a paid model API are not required. The first setup needs internet access for Python packages and the embedding model; subsequent runs use the local model cache. Ollama is optional.

## How the pieces fit together

```text
Reviewed PDFs + data/manifest.csv
                 |
                 v
        python -m src.pipeline
                 |
     bronze -> silver -> gold chunks
                 |
                 v
       PostgreSQL + pgvector
                 |
     shared RetrievalService
       /                 \
 Streamlit app         Evaluator
       |                    |
 evidence + answer     metrics and logs
       |                    |
 BNSS §35 built        same retrieval/gate
 from statute; other
 answers optionally
 use local Ollama
```

The app and evaluator use the same retrieval service and confidence gate. See [docs/architecture.md](docs/architecture.md) for more detail.

## App preview

The screenshot below shows the app displaying an answer with its retrieved legal evidence and source metadata.

![Indian Criminal Law Research Assistant app screenshot](previews/app-screenshot.png)

Watch the [screen recording of the app workflow](previews/Recording%202026-12-10%20220636.mp4) to see a search and evidence review in action. The complete three-page preview is also available as a [PDF](previews/Indian%20Criminal%20Law%20Research%20Assistant.pdf).

## Project map

| Path | Purpose |
|---|---|
| `src/pipeline.py` | Extracts, normalizes, chunks, and checks source documents. |
| `src/index_pgvector.py` | Embeds changed passages and refreshes the PostgreSQL search index. |
| `src/retrieval.py` and `src/hybrid_retrieval.py` | PostgreSQL vector, full-text, and hybrid search implementation. |
| `src/section_retrieval.py` | Puts an explicitly requested section from a named Act at the top of retrieval results. |
| `src/retrieval_service.py` | Shared retrieval, scope checks, confidence gate, and query logging used by the app and evaluator. |
| `src/comparison_retrieval.py`, `config/comparison_topic_sections.json` | Curated section coverage for explicit comparison questions; keeps mapped provisions together and reports missing topics. |
| `src/app.py` | Streamlit interface. |
| `src/answer.py` and `src/groundedness.py` | Optional local Ollama answer and claim-support check. |
| `src/postgres_store.py`, `migrations/` | PostgreSQL schema, corpus storage, and query logs. |
| `eval/questions.jsonl` | Reviewed retrieval questions and expected source/section labels. |
| `eval/run_eval.py` | Retrieval, ranking, abstention, and optional groundedness evaluation. |
| `eval/calibrate_gate.py` | Helps select a confidence threshold from labeled questions. |
| `eval/check_regression.py` | Fails when key metrics drop below the recorded baseline tolerance. |
| `tests/` | Offline unit tests for pipeline, retrieval, logging, and evaluation logic. |

## Requirements

- Windows PowerShell and Python 3.10 or newer.
- PostgreSQL running on this computer, with the pgvector extension installed for that PostgreSQL version.
- Internet access for the first package/model download.
- Optional: Ollama and a local model for answer drafting and groundedness checks.

The raw PDFs and generated `data/processed` files are intentionally not distributed through Git. A new checkout must obtain reviewed source PDFs and place them at the paths listed in `data/manifest.csv`. The manifest template is `data/manifest.example.csv`. Source links and collection rules are in [docs/data-sources.md](docs/data-sources.md). For a code walkthrough and explanation of how requests flow through the system, see [docs/architecture.md](docs/architecture.md).

## First-time setup on Windows

Open PowerShell in the project folder and install the Python dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first use of the embedding model may show a Hugging Face warning about an unauthenticated download. It is normally informational; no token is needed for the current model. A `HF_TOKEN` can help with Hub rate limits.

### Connect to PostgreSQL

Start the PostgreSQL service. The default connection string is:

```text
postgresql://lawrag:lawrag-local@127.0.0.1:5432/lawrag
```

The PostgreSQL database and login role must already exist. If you need to create them, open the PostgreSQL SQL Shell or connect with `psql` as your PostgreSQL administrator:

```powershell
psql -U postgres -h 127.0.0.1 -p 5432
```

Then run the following once (replace the sample password):

```sql
CREATE ROLE lawrag LOGIN PASSWORD 'replace-with-a-local-password';
CREATE DATABASE lawrag OWNER lawrag;
```

If your role, password, host, port, or database name differs, set the connection string in the current PowerShell window. Do not save a real password in a tracked file:

```powershell
$env:PGVECTOR_DSN = "postgresql://lawrag:YOUR_PASSWORD@127.0.0.1:5432/lawrag"
```

The database server must have pgvector installed. The migrations enable the extension and create the corpus and query-log tables. Apply migrations with:

```powershell
python -m src.migrate_postgres
```

If PostgreSQL reports `password authentication failed`, check `PGVECTOR_DSN` against the role and password configured on your own server. If it reports that the `vector` extension is unavailable, install the matching pgvector extension for that PostgreSQL server before retrying.

## Prepare and index the corpus

1. Download reviewed, text-readable PDFs from official sources. The project does not include or automatically download them.
2. Put each PDF at the `source_file` path in `data/manifest.csv`, usually under `data/raw/`.
3. Review the manifest's source ID, title, official URL, version/effective date, jurisdiction, and parse notes. Keep statutes and judgments correctly identified.
4. Build the local text stages:

   ```powershell
   python -m src.pipeline
   ```

5. Open `data/processed/pipeline_quality_report.json`. Continue only when `outputs_published` is `true` and `errors` is empty; review warnings and verify affected passages against the official PDFs before indexing.
6. Build or refresh PostgreSQL search:

   ```powershell
   python -m src.index_pgvector
   ```

The first index build converts passages into vectors and may take a few minutes. Later builds reuse vectors for unchanged passages and embed only changed or new passages. Removed source passages are removed from the index. Run the pipeline and indexer again when the source PDFs, manifest, extraction, normalization, or chunking changes. The extractor and normalizer versions invalidate cached stages when their behavior changes. Code-only changes and evaluation-question changes do not require reprocessing or re-embedding.

## Start the application

With PostgreSQL running and the corpus indexed:

```powershell
streamlit run src/app.py
```

The app opens in your browser. Enter a question and choose **Search sources**. For a useful first query, try:

> Under the Bharatiya Nyaya Sanhita, what distinguishes theft, snatching, and robbery? Explain the key elements and punishments, citing the relevant sections from the supplied sources.

By default, the app returns retrieved evidence without an LLM-generated draft. Review the passage text and official-source link yourself. For mapped comparisons such as theft, snatching, and robbery under the BNS, the service retrieves sections 303, 304, and 309 together. It reports missing mapped topics and suppresses a generated comparison when coverage is incomplete. Extend the reviewed mapping in `config/comparison_topic_sections.json` when adding another supported comparison.

### Optional Ollama answer generation

Install and start Ollama separately, then download a model. For example:

```powershell
ollama pull qwen3.5:4b
```

In the app, enable **Generate an answer with local Ollama** and select the installed model. This model runs on your computer; it may be slow or produce an unusable draft. If evidence markers are missing or invalid, the app omits the draft and leaves the source passages available.

BNSS §35 arrest questions use a source-built summary and do not depend on Ollama. For other generated answers, the additional **Check whether cited passages support each claim** option sends a second request to Ollama. Its output is an estimate, not legal validation. You can use evidence-only search without installing Ollama.

## Evaluate retrieval

The checked-in `eval/questions.jsonl` file has one JSON object per line. A question can include expected source IDs, expected section numbers, and whether the correct behavior is to abstain. Review these labels whenever the corpus changes.

Run the hybrid evaluation:

```powershell
python eval/run_eval.py --retrieval-mode hybrid
```

The report includes:

- `recall_at_k`: share of in-scope questions where an expected source appears in the top results.
- `mrr_at_k`: ranking quality based on where the first expected source appears.
- `section_hit_at_k`: share of section-labeled questions where **all** expected source/section pairs are retrieved.
- `expected_section_recall_at_k`: average share of expected source/section pairs retrieved for each section-labeled question.
- `any_expected_section_hit_at_k`: diagnostic only; it is 1 when at least one expected section is found, even if others are missing.
- `abstain_precision`: among questions the gate abstained on, the share labeled as expected abstentions.
- `confidence_gate_abstention_rate_for_expected_abstentions`: share of labeled abstention questions correctly rejected.

When a question lists multiple expected sections, the strict section-hit score passes only if every labeled section is retrieved. Check `section_failures` in the JSON output for the exact missing section pairs. The calibration script also treats an accepted answer as supported only when every labeled section is present.

These metrics evaluate retrieval and gate behavior on the labeled question set. They do not establish answer correctness, citation support, current-law status, or legal safety.

To review confidence-threshold calibration without writing the config:

```powershell
python eval/calibrate_gate.py --retrieval-mode hybrid
```

After reviewing the labels and report, write the selected threshold with:

```powershell
python eval/calibrate_gate.py --retrieval-mode hybrid --write-config
```

To include the optional Ollama claim-support estimate in an evaluation:

```powershell
python eval/run_eval.py --retrieval-mode hybrid --check-groundedness --ollama-model qwen3.5:4b
```

This takes longer because it generates answers and makes an additional local-model check for accepted questions.

## Record and check a regression baseline

The regression check compares recall, MRR, abstain precision, complete section hit, and expected-section recall. Because section-hit semantics have been tightened, review the latest report and refresh `config/regression_baseline.json` once before relying on regression checks:

```powershell
python eval/run_eval.py --retrieval-mode hybrid --record-baseline
```

This records the reviewed result for the current question set. After that, check for metric drops with:

```powershell
python eval/check_regression.py --tolerance 0.05
```

The check compares recall, MRR, abstain precision, complete section hit, and expected-section recall with the baseline. It allows an absolute drop of at most 0.05 and requires the same question-set hash and `top_k`. If you intentionally change questions or labels, review the change and capture a new baseline explicitly.

The regression command needs the same gold corpus, question set, and PostgreSQL/pgvector index. This repository excludes generated corpus files, so a hosted CI runner must be provisioned with those same inputs and a PostgreSQL service before it can run the check.

Run the offline unit tests with Python's built-in test runner:

```powershell
python -m unittest discover -s tests -v
```

## Query logs and privacy

Hybrid and pgvector app/evaluator queries are saved in your local PostgreSQL `query_logs` table. Logs include raw question text, filters, retrieved passage IDs and scores, retriever, gate decision, latency, displayed answer, and any groundedness result. Avoid entering client names, private case facts, or other sensitive information.

To inspect recent entries in `psql`:

```sql
SELECT created_at, query_origin, query_text, retrieved_chunk_ids,
       retriever_used, gate_decision, retrieval_latency_ms,
       answer_generated, groundedness
FROM query_logs
ORDER BY created_at DESC
LIMIT 20;
```

To clear logs when they are no longer needed, connect to the project database and run:

```sql
DELETE FROM query_logs;
```

## Legal source and version rules

- Prefer official India Code, e-Gazette, Ministry, and court sources.
- Record each source's URL, version/effective date, retrieval date, checksum, rights status, and parsing warnings.
- Check commencement, amendments, state notifications, savings provisions, and later judgments separately.
- Keep judgments distinct from statutes and record which law a judgment interprets; a judgment about an earlier code may not answer a question about the current code.
- Do not index commercial headnotes or third-party annotations without permission.
- Verify every material conclusion against current official sources. This prototype may omit relevant law and is not legal advice.
