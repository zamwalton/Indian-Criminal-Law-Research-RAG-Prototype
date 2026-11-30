# Local Build and Cost Notes

## Recommended setup

Run document processing, retrieval, evaluation, and the interface on your own computer. The project uses a local Python pipeline, local PostgreSQL with pgvector, and an optional local Ollama model. Cloud data platforms and hosted model APIs are not part of the workflow.

## What runs locally

| Part | Local choice | Cost and limits |
|---|---|---|
| Source files | Reviewed PDFs under data/raw | No cloud storage charge; keep private and maintain backups. |
| Document pipeline | Python and pypdf | No service fee; scanned PDFs need separate OCR review. |
| Embeddings | SentenceTransformers model downloaded to the local cache | No per-request API fee; uses disk, RAM, CPU/GPU, and an initial download. |
| Vector and text search | PostgreSQL with pgvector | No managed database charge; PostgreSQL must be installed and running locally. |
| Answer drafting | Optional Ollama model | No hosted-token fee; speed and quality depend on local hardware. |
| User interface | Streamlit on localhost | No hosting charge; keep the development server private. |

## Local run sequence

1. Install Python requirements.
2. Add reviewed source PDFs and update data/manifest.csv.
3. Run python -m src.pipeline.
4. Run python -m src.migrate_postgres once per local database.
5. Run python -m src.index_pgvector after building or changing the gold corpus.
6. Start the app with streamlit run src/app.py.
7. Run the hybrid evaluator and calibration script after changing retrieval behavior or benchmark labels.

Generated bronze, silver, gold, vector-index, and raw-source artifacts are kept out of Git. A new checkout needs the source corpus separately.

## Free-use boundaries

- No AWS account or cloud workspace is needed to run the project.
- No hosted embedding or LLM API is called.
- The embedding model and local model have their own licenses; review them before distributing model files or derived materials.
- Internet access may be needed once to install packages and download model weights. The app can use cached weights afterward.
- Local storage, electricity, hardware, and internet costs still belong to the user.
- This is an educational prototype, not a legal service. Review the official source, its version, and all citations manually.

## Data handling

Keep source PDFs and private case material out of Git. Use only official or appropriately licensed materials. The prototype must not receive real client facts or confidential case files.
