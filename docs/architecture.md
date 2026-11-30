# RAG Architecture

This diagram shows the current prototype: local document preparation, optional Databricks processing, local retrieval using lexical, FAISS, or PostgreSQL/pgvector search, optional local answer generation, and retrieval-only evaluation.

```mermaid
flowchart LR
    subgraph Sources[Reviewed source collection]
        manifest[data/manifest.csv]
        pdfs[data/raw official PDFs]
        manifest --> localBuild
        pdfs --> localBuild
    end

    subgraph LocalPrep[Local preparation]
        localBuild[python -m src.pipeline]
        bronze[data/processed/bronze_documents.jsonl]
        silver[data/processed/silver_documents.jsonl]
        gold[data/processed/gold_chunks.jsonl]
        localBuild --> bronze --> silver --> gold
    end

    subgraph Databricks[Optional Databricks Free Edition path]
        dbBronze[Upload bronze JSONL to Volume]
        dbSilver[01 Bronze ingest and 02 Silver normalize]
        dbGold[03 Gold section chunking]
        dbExport[Export reviewed gold JSONL locally]
        dbBronze --> dbSilver --> dbGold --> dbExport
    end
    bronze -. optional upload .-> dbBronze
    dbExport -. alternative gold input .-> gold

    subgraph Runtime[Local Streamlit application]
        ui[Streamlit UI]
        query[Research question]
        scope[Corpus scope check]
        lawFilter[Filter by named law, when specified]
        chunks[Load and cache gold passages]
        mode{Retrieval mode}
        encode[SentenceTransformer encodes corpus and query]
        faiss[FAISS similarity search]
        faissCache[(Persistent local FAISS index)]
        pgvector[PostgreSQL with pgvector exact cosine search]
        pgvolume[(Persistent local vector volume)]
        bm25[BM25 lexical search]
        topk[Top-k passages]
        gate[Confidence gate]
        evidence[Accepted source passages]
        abstain[Abstain / show no evidence]
        evidenceOnly[Default evidence-only display]
        ollama[Optional local Ollama model]
        citationCheck[Check for valid evidence IDs]
        result[Display answer and passages]

        ui --> query --> scope
        scope -->|out of corpus| abstain
        scope -->|supported query| lawFilter --> mode
        gold --> chunks
        chunks --> mode
        chunks --> encode
        chunks --> bm25
        mode -->|auto or embeddings selected| encode --> faiss
        faiss <--> faissCache
        mode -->|pgvector selected| encode --> pgvector
        pgvector <--> pgvolume
        mode -->|lexical selected or embedding fallback| bm25
        faiss --> topk
        pgvector --> topk
        bm25 --> topk
        topk --> gate
        gate -->|rejected| abstain
        gate -->|accepted| evidence
        evidence --> evidenceOnly --> result
        evidence -->|generation enabled| ollama --> citationCheck
        citationCheck -->|valid IDs| result
        citationCheck -->|missing or invalid IDs: omit draft and show warning| result
    end

    subgraph Evaluation[Separate retrieval evaluation]
        questions[eval/questions.jsonl]
        runner[python eval/run_eval.py with optional retrieval mode]
        metrics[Recall@k, section_hit@k, expected-abstention rate]
        questions --> runner
        gold --> runner
        runner --> metrics
    end

    classDef optional stroke-dasharray: 5 5;
    class dbBronze,dbSilver,dbGold,dbExport,ollama,faissCache,pgvector,pgvolume optional;
```

## What the evaluation covers

The evaluator calls the retriever and confidence gate. It measures expected source retrieval, expected section retrieval, and abstention on labeled out-of-corpus questions. It does not run Ollama or grade generated answers and citations.

## Runtime notes

- The Streamlit app caches its retriever in memory for the running process. FAISS saves its corpus index under `data/index/faiss/`; after the first build, later app starts load that index rather than re-embedding passages. In pgvector mode, the first index build stores corpus vectors in PostgreSQL; later app starts reuse those vectors and encode only each query.
- pgvector uses exact cosine nearest-neighbor search for this small corpus, keeping full recall without requiring an approximate index. Its named Docker volume persists across restarts.
- If embedding packages or model loading are unavailable, the retriever falls back to lexical BM25 search.
- Ollama is an optional local HTTP service. Retrieved passages are sent to it only when answer generation is enabled.
- Databricks is an optional preparation path. The local Streamlit app still reads `data/processed/gold_chunks.jsonl`.
