# Indian Criminal Law Research RAG Prototype

A small educational prototype for searching a manually curated sample of Indian criminal-law statutes and Supreme Court judgments. It preserves provenance and separates statutory text from judicial interpretation. It is not legal advice and does not establish whether an authority remains current or good law.

## Cost and architecture

The core demo uses Databricks Free Edition for optional bronze/silver/gold processing and runs retrieval and the interface locally. The local application offers built-in BM25 lexical search, optional sentence-transformer embeddings with FAISS, or persistent PostgreSQL/pgvector search. Answer synthesis can use a local Ollama model, but evidence-only mode needs no LLM. There are no hosted model API calls in this project. See the [RAG architecture diagram](docs/architecture.md) for the component flow.

AWS S3 is optional and is not directly connected to Databricks Free Edition. Do not create paid cloud resources for the core demo. Read [the full build plan](full-build-plan.md) and [the free-build research](research-and-cost-plan.md) before provisioning anything.

## Current status

The project code and pipeline are scaffolded; the official source corpus has not been downloaded or reviewed yet. No legal documents are included. The example manifest is a template only. Add small, manually reviewed files from official sources before running ingestion.

## Local setup

Use Python 3.10 or later.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Optional semantic retrieval:

```powershell
python -m pip install -r requirements-embeddings.txt
```

To build the saved FAISS index before launching the app, run `python -m src.index_faiss` after the pipeline has created `data/processed/gold_chunks.jsonl`. The index is stored under `data/index/faiss/` (ignored by Git) and is reused on later app starts as long as the passages and embedding model are unchanged. The first build still embeds the corpus; subsequent searches embed only the question. The app also caches the loaded retriever while it stays running.

Optional persistent vector search with local PostgreSQL and pgvector:

```powershell
python -m pip install -r requirements-pgvector.txt
```

Start Docker Desktop, then start the local database:

```powershell
docker compose up -d
```

After building the gold corpus below, create or refresh its vector index with `python -m src.index_pgvector`, then select `pgvector` in the app's Retrieval mode. The first index build downloads/loads the local embedding model and embeds the corpus; later app starts reuse passage vectors stored in the named PostgreSQL volume and embed only each new question. The database is bound to this computer (`127.0.0.1`) and uses the default local connection string. Set `PGVECTOR_DSN` if you configure another PostgreSQL instance. To stop PostgreSQL while retaining the index, run `docker compose down`; removing the volume also removes the saved vectors. pgvector uses exact cosine nearest-neighbor search for this prototype corpus.

`data/manifest.csv` is prefilled with the three official act source records. Download the PDFs in a browser or run `powershell -ExecutionPolicy Bypass -File scripts/download_sources.ps1` when the official site is reachable. The helper refuses to overwrite existing files, checks the PDF signature, and prints SHA-256 hashes. Review those hashes and fill `downloaded_at` and `content_sha256` in the manifest. Keep only files whose sources and reuse terms you have reviewed. PDFs need selectable text; scanned PDFs are recorded as empty/unreadable and require separate OCR review. Copy `data/manifest.example.csv` when adding other source types.

Build bronze, silver, and gold JSONL exports:

```powershell
python -m src.pipeline
```

Outputs go to `data/processed/` and are excluded from Git. For FAISS, run `python -m src.index_faiss` to build its persistent index. For pgvector, run `python -m src.index_pgvector` to create or refresh the database index. Both commands can reuse existing vectors when the corpus is unchanged.

Start the interface:

```powershell
streamlit run src/app.py
```

By default the app retrieves passages and shows an evidence-only response. To enable semantic search, install the optional embedding dependencies; the first run downloads the embedding model. To enable local answer synthesis, install and run [Ollama](https://ollama.com/) separately, then download a model with `ollama pull <model-name:tag>`. The app lists models installed in Ollama in its sidebar, where you can select one for answer generation. Model performance varies by machine. If local model generation is unavailable, keep evidence-only mode; the app will not call a paid API.

## Databricks Free Edition path

1. Generate a small local bronze export with `python -m src.pipeline` after adding source files.
2. Upload `bronze_documents.jsonl` to a Unity Catalog Volume in your Free Edition workspace.
3. Import/run `notebooks/01_bronze_ingest.py`, then `02_silver_normalize.py`, then `03_gold_chunk.py`.
4. Review the tables and chunk boundaries, then export the gold output to a local JSONL file named `data/processed/gold_chunks.jsonl` for the app.

The notebook scripts default to `workspace.default` and `/Volumes/workspace/default/legal_rag`; update the widgets for your workspace. Free Edition storage and features can change, and usage is quota limited. If volume upload/export is unavailable, use the local pipeline and document that Databricks was not used for that run; do not switch to a paid workspace without separately checking costs.

## Evaluation

Copy `eval/questions.example.jsonl` to `eval/questions.jsonl` and replace placeholders with manually checked questions and source IDs. Run:

```powershell
python eval/run_eval.py
```

To run the same labeled questions against a backend, use `python eval/run_eval.py --retrieval-mode embeddings` or `python eval/run_eval.py --retrieval-mode pgvector`. The FAISS evaluation reuses the saved disk index; pgvector requires its database to be started and `requirements-pgvector.txt` installed. Other choices are `--retrieval-mode lexical`; `auto` is the default. The report measures retrieval coverage only. Add `expected_section_numbers` for questions that require a particular statute section; the evaluator then reports `section_hit_at_k` as well as source-document `recall_at_k`. A person must review whether each citation supports the answer and whether the source is current and applicable.

## Source and version rules

- Prefer India Code, e-Gazette, and official court sources.
- Preserve the downloaded original, URL, checksum, date retrieved, version, and parse warnings.
- Do not include commercial headnotes or third-party annotations in the source corpus.
- Tag judgments by the statutes they interpret. A case interpreting IPC/CrPC/Indian Evidence Act must not silently be presented as construing BNS/BNSS/BSA.
- Verify commencement, amendments, and later cases against official sources on each corpus refresh. Do not auto-label an authority as good law.
- Never use real client facts or private case files in this demo.

See [full-build-plan.md](full-build-plan.md) and [research-and-cost-plan.md](research-and-cost-plan.md) for the detailed build plan and research. See the [Supreme Court website policy](https://www.sci.gov.in/website-policies/) and the [Copyright Act, 1957](https://copyright.gov.in/Copyright_Act_1957/chapter_xi.html) before redistributing source materials.
