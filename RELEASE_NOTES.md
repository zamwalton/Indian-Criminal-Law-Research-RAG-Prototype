# Indian Criminal Law Research Assistant — v0.1.0

**Release status:** Educational prototype / initial public release  
**Suggested Git tag:** `v0.1.0`

## About this release

This release provides a local research prototype for searching a manually reviewed corpus of Indian criminal-law sources. It includes a local PDF ingestion pipeline, PostgreSQL/pgvector hybrid retrieval, a Streamlit interface, evaluation tools, and optional local Ollama answer drafting.

This is an educational prototype, not legal advice. It searches only the documents supplied to its corpus and cannot confirm that a law is current, complete, applicable, or binding.

## Highlights

- Local PDF extraction, normalization, chunking, provenance tracking, and pipeline quality reports.
- Local PostgreSQL storage with pgvector embeddings and full-text search combined through hybrid ranking.
- A shared retrieval service and confidence gate used by both the app and evaluator.
- Explicit statute-section lookup and reviewed mappings for selected comparison questions.
- Source-built BNSS §35 arrest summary with separate sections for the seven-year rule, the over-seven-years/death ground, the special safeguard, and notice consequences. It checks that required text is present in the retrieved passage before displaying the summary.
- Optional Ollama generation and claim-support estimate for other questions.
- Retrieval evaluation, threshold calibration, regression checks, and offline unit tests.
- Local PostgreSQL query logging for retrieval and answer diagnostics.

## Requirements

- Windows with PowerShell (the documented setup target).
- Python 3.10 or newer.
- PostgreSQL with the pgvector extension available to that server.
- Reviewed source PDFs, stored at the paths in `data/manifest.csv`.
- Internet access for initial Python package and embedding-model downloads.
- Optional: Ollama and a locally installed model for ordinary answer generation and claim-support checks.

AWS, Databricks, Docker, hosted model APIs, and hosted vector databases are not required.

## Install and configure

From the repository directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start PostgreSQL. Create a local database and login role if needed, then configure the connection string for the current PowerShell session. Replace the example credentials with your local values:

```powershell
$env:PGVECTOR_DSN = "postgresql://lawrag:YOUR_PASSWORD@127.0.0.1:5432/lawrag"
```

Apply database migrations:

```powershell
python -m src.migrate_postgres
```

Obtain the reviewed official PDFs separately; raw PDFs are not included in this repository. Confirm each path and metadata row in `data/manifest.csv`.

## Build the corpus and start the app

Run the document pipeline and inspect its quality report before indexing:

```powershell
python -m src.pipeline
Get-Content data/processed/pipeline_quality_report.json
```

Proceed only when the report says outputs were published and contains no errors. Review warnings and verify extracted text against its official PDF. Then build or refresh the search index:

```powershell
python -m src.index_pgvector
streamlit run src/app.py
```

The app defaults to hybrid retrieval and evidence display. For the BNSS §35 source-built arrest summary, enable the answer option and ask a relevant arrest question; the summary itself is generated from the retrieved statute and does not call Ollama. Other questions can use evidence-only mode or optional Ollama generation.

## Evaluate and test

Run labeled hybrid retrieval evaluation:

```powershell
python eval/run_eval.py --retrieval-mode hybrid
```

Review and calibrate the confidence threshold:

```powershell
python eval/calibrate_gate.py --retrieval-mode hybrid
```

Run optional local-model claim-support evaluation:

```powershell
python eval/run_eval.py --retrieval-mode hybrid --check-groundedness --ollama-model qwen3.5:4b
```

Run offline unit tests:

```powershell
python -m unittest discover -s tests -v
```

Evaluation scores describe behavior on the supplied labeled test set. They do not measure general legal correctness, current-law status, or citation validity. Review questions, expected labels, retrieved passages, and answers manually.

## Known limits

- The corpus is manually supplied and may omit statutes, amendments, notifications, judgments, or binding authorities.
- Source metadata dates do not establish that a provision remains current.
- The BNSS §35 source-built summary is a specific rule-based feature, not a general legal answer engine. It fails closed when required source wording is missing or extraction differs.
- Other Ollama drafts can be incomplete, slow, or incorrect. Evidence markers and the optional support estimate do not prove legal accuracy.
- Local query logs contain raw question text and displayed answers. Do not enter confidential client facts or sensitive personal data.
- Verify material against current official sources and seek qualified legal review before relying on it.

## Project guides

- [README and complete setup/run instructions](README.md)
- [Architecture and code learning guide](docs/architecture.md)
- [Official source links and corpus rules](docs/data-sources.md)
- [Local build plan](full-build-plan.md)
- [Local cost and data-handling notes](research-and-cost-plan.md)
