# Full Build Plan: Indian Criminal Law Research RAG

**Plan date:** 2 November 2026  
**Project mode:** Personal, educational prototype  
**Cost target:** $0 recurring spend; AWS is optional and isolated as a time-limited demonstration  
**Status:** Planning only. No application, corpus, cloud resources, or model endpoints have been created.

This plan turns the research note into an executable project sequence. It assumes the user's computer can run Python and a small local model. If local generation is too slow, the first release will still work as a retrieval and evidence viewer with extractive answers and abstention.

## 1. Product outcome

Build a local legal research demo that accepts a question about a small, versioned collection of Indian central criminal laws and selected Supreme Court judgments. It returns relevant primary-source passages, marks each passage as legislation or judgment, shows source/date/citation information, and abstains when the collection does not support an answer.

The project demonstrates two linked skills:

1. **Databricks data engineering:** source ingestion, bronze/silver/gold transformations, quality checks, and portable exports using Databricks Free Edition.
2. **RAG application engineering:** local embeddings, vector retrieval, evidence-grounded answer generation, citations, abstention, and a small evaluation set.

The user-visible output is an educational research aid. It is not legal advice, does not determine whether an authority remains good law, and must direct the reader to verify the primary source and current legal position.

## 2. Locked architecture and cost boundary

```text
India Code + Gazette + Supreme Court official judgments
                 |
      manually curated source manifest
                 v
     local raw-source folder (private)
                 |
   small manual upload/download transfer
                 v
Databricks Free Edition: bronze -> silver -> gold
                 |
       portable gold-chunk export
                 v
Local Python: embeddings -> FAISS -> local model
                 |
      local Streamlit research interface
```

### Included in the required build

- Databricks Free Edition for batch processing and inspectable Delta outputs where supported.
- Local Python, a compact open embedding model, FAISS CPU, and local answer generation (Ollama or another locally runnable model selected after a hardware check).
- Local Streamlit interface; no public hosting.
- Manual, limited corpus collection from official sources.
- Retrieval/citation/abstention evaluation and project documentation.

### Excluded from the required $0 build

- A direct S3 integration with Databricks Free Edition.
- Paid Databricks trials, jobs, vector search, model serving, or other paid endpoints.
- Hosted embedding or LLM APIs, paid hosting, always-on cloud compute, managed databases, NAT Gateway, or streaming.
- Automated large-scale scraping or redistribution of court documents.
- A claim that judgments are current, controlling, or good law based solely on retrieval.

### Optional AWS exercise

Only after the core project works, optionally copy a tiny set of source files to a private S3 bucket if the user's AWS account is eligible and the current plan terms are understood. Keep public access blocked, check billing/credits first, set alerts, document cleanup, and remove the resources after the demo. This branch is not needed for project functionality and is not part of the strict $0 recurring-cost promise.

## 3. Scope decisions

### First corpus release

- Three central statutes: Bharatiya Nyaya Sanhita, 2023 (Act 45); Bharatiya Nagarik Suraksha Sanhita, 2023 (Act 46); Bharatiya Sakshya Adhiniyam, 2023 (Act 47).
- Official commencement and amendment notifications needed to describe dates and exceptions.
- 8–15 manually selected Supreme Court judgments across arrest, bail, FIR/investigation, confession/evidence, fair trial, sentencing, and circumstantial evidence.
- Include only enough repealed-code material to mark transitional and legacy-law authority accurately. Do not expand into every state law or all Indian criminal case law.
- English text for release 1. Add translations only as a separately sourced and quality-reviewed follow-on.

### User queries and data handling

- Demo queries should be fictional/general legal research questions, not real client facts.
- Do not collect or persist raw queries by default. If local query history is ever added, make it opt-in and document retention/deletion.
- Keep original source files and derived indexes out of Git unless their reuse terms are specifically confirmed.

## 4. Phases, tasks, and exit criteria

### Phase 0 — Freeze the design and confirm the machine

**Tasks**

1. Confirm the no-recurring-spend boundary and personal/non-commercial use.
2. Check the computer's operating system, available RAM, free disk, and whether virtualization/installation is restricted.
3. Choose a locally runnable model only after checking machine capacity; have extractive-only mode as fallback.
4. Create the repository skeleton and configuration examples, with raw data, secrets, and generated indexes ignored.
5. Create a cost checklist that explicitly says no paid APIs, no paid Databricks trial, and no AWS resources in the core path.

**Deliverables**

- `README.md` with goal, limits, and quick architecture.
- `docs/full-build-plan.md` (this plan) and `docs/research-and-cost-plan.md`.
- `.gitignore`, `requirements.txt` or a lock file, `config.example.yaml`.

**Exit criteria**

- Hardware and local-generation fallback are recorded.
- Every required service is either no-cost under its current terms or local; AWS is marked optional.

### Phase 1 — Source selection and provenance manifest

**Tasks**

1. Download the three acts from India Code and collect the relevant commencement/amendment notices from e-Gazette.
2. Select 8–15 decisions using the Supreme Court judgment portal; prioritize coverage diversity rather than case count.
3. For each judgment, verify the citation and the statutes it interpreted from the official document itself.
4. Save untouched source files locally and add a manifest row for each file.
5. Record file checksums, source URLs, dates retrieved, parse status, and a rights/source note.
6. Exclude third-party headnotes, reporter annotations, and nonofficial summaries from source text.

**Deliverables**

- `data/manifest.csv` (metadata only).
- `data/raw/` (ignored by Git).
- `docs/data-sources.md` (selection rationale and source links).
- A short list of deferred sources and unresolved metadata.

**Exit criteria**

- Every raw file maps to a manifest row and an original official URL.
- Each statute record contains its act number and known effective/commencement notes.
- Each judgment states its source citation and whether it concerns legacy or new codes; unknown facts remain blank rather than guessed.
- No bulk crawler or unreviewed third-party corpus was used.

### Phase 2 — Databricks bronze ingestion

**Tasks**

1. Create/use Databricks Free Edition and verify current limits and non-commercial terms.
2. Upload a small manifest and source sample through supported Free Edition storage; do not configure an external S3 location.
3. Build `01_bronze_ingest.py` to register one row per input source with raw/minimally parsed text, filename, checksum, source metadata, ingest timestamp, and parse status.
4. Quarantine unreadable/scanned PDFs and record the error; do not silently drop them.
5. Use a small representative sample first so notebook quota is not wasted.

**Deliverables**

- Notebook `notebooks/01_bronze_ingest.py`.
- Bronze table or portable bronze export.
- Parse/quarantine summary.

**Exit criteria**

- Re-running ingestion does not duplicate documents with matching checksums.
- Every failed parse is inspectable and linked to its input file.
- No credentials or personal data are embedded in the notebook.

### Phase 3 — Normalize into silver

**Tasks**

1. Build `02_silver_normalize.py` to clean encoding and whitespace while preserving headings and legal paragraph/section structure.
2. Normalize dates and document types; keep missing metadata null.
3. Separate acts, notifications, judgments, and historical-law sources by type.
4. Attach status fields: `statute_version`, `law_interpreted`, `effective_from`, `effective_to` (only if supported), `rights_status`, and `quality_status`.
5. Produce data-quality counts: missing URL, empty text, duplicate checksum, parse warning, and questionable citation.

**Deliverables**

- Notebook `notebooks/02_silver_normalize.py`.
- Silver table/export.
- `docs/data-quality.md` with checks and known corpus gaps.

**Exit criteria**

- Every silver document links to one bronze record.
- Statutes and judgments remain distinguishable.
- Section numbers, case paragraphs/citations, and source metadata survive cleaning.
- Quality failures appear as counts and quarantined records.

### Phase 4 — Legal-aware chunking and gold export

**Tasks**

1. Build `03_gold_chunk.py`.
2. Chunk legislation primarily by section/subsection and judgment text by paragraph or coherent heading, with a target size around 400–700 words as an initial tunable choice.
3. Keep provisos, explanations, exceptions, and headings with the section they qualify; use overlap only when a boundary requires it.
4. Carry document type, act/section or case/citation, decision/effective date, source URL, source document ID, and chunk ID onto every chunk.
5. Export a small gold dataset to JSONL or Parquet and download a local backup.

**Deliverables**

- Gold chunks table/export.
- `data/processed/gold_chunks.*` (ignored by Git).
- Chunk audit sample showing source text and chunk boundaries.

**Exit criteria**

- Every chunk maps to a source document and source URL or an explicit missing-source quarantine.
- Statutory and case-law chunks do not merge together.
- Manual review finds no recurring split errors around sections, provisos, or judgment paragraphs.

### Phase 5 — Local embeddings and retrieval

**Tasks**

1. Select and pin a compact embedding model with a license suitable for the educational prototype.
2. Add `src/index_corpus.py` to build embeddings from gold chunks and cache them using content hash plus model version.
3. Build a local FAISS CPU index with an adjacent metadata store; ensure IDs map back to chunk records.
4. Add `src/retrieval.py` to retrieve top-k chunks, deduplicate neighboring chunks, and return relevance scores plus citation metadata.
5. Add a simple baseline lexical search to compare against embeddings where feasible.

**Deliverables**

- `src/index_corpus.py`, `src/retrieval.py`.
- `data/processed/index/` (ignored by Git).
- A retrieval smoke report with representative queries.

**Exit criteria**

- Index rebuilds from gold export without manual editing.
- Each result resolves to original source and exact chunk text.
- Re-running without corpus/model changes reuses cached embeddings.
- Rebuilding after a content or model version change invalidates the affected cache entries.

### Phase 6 — Evidence-grounded response and abstention

**Tasks**

1. Implement `src/answer.py` with a local model selected in Phase 0; if unavailable or too slow, use extractive mode.
2. Prompt the model to use only retrieved evidence, distinguish legislation from judicial interpretation, and say when evidence is insufficient.
3. Require references for material claims: act and section or case title/citation, court/date where available, and source link.
4. Show retrieved evidence separately from generated prose.
5. Add a deterministic no-evidence rule: if retrieval returns too little usable evidence, skip generation and show the abstention response.
6. Do not call a hosted API as an automatic fallback.

**Deliverables**

- `src/answer.py`.
- Prompt and response schema in `config.example.yaml` or `docs/answer-policy.md`.
- Example answer fixtures with verified citations.

**Exit criteria**

- Every displayed citation resolves to an actual retrieved chunk.
- An unanswerable query produces an explicit abstention.
- The answer labels authorities interpreting earlier criminal codes.
- Disclaimer and source-version/date context are always visible.

### Phase 7 — Local application and usability

**Tasks**

1. Build `src/app.py` as a local Streamlit interface.
2. Include question box, answer/abstention, evidence cards, source type, citation, date/version, and direct official source links.
3. Add filters for legislation versus judgments and, if useful, new-code versus legacy-law authorities.
4. Add a “corpus coverage” panel listing included sources and last checked date.
5. Keep the server local; do not publish or expose it publicly in the free prototype.

**Deliverables**

- A usable local demo.
- `README.md` setup/run steps and screenshot only if useful.
- `docs/responsible-use.md` with limitations and verification instructions.

**Exit criteria**

- A new user can install dependencies, load the index, ask a question, inspect citations, and stop the app following the README.
- The application does not present generated text as legal advice.
- There is no telemetry or persistent raw-query log by default.

### Phase 8 — Evaluation, hardening, and handoff

**Tasks**

1. Create 20–30 reviewed questions with expected supporting source IDs and expected abstentions.
2. Measure Recall@5, citation resolution, manual citation support, abstention behavior, parse failures, and response latency.
3. Include hard cases: old-code judgment, commencement/date issue, mixed statute/judgment answer, underspecified question, and no-evidence question.
4. Review the source pages again before release and record a new corpus snapshot date.
5. Review Git contents for raw documents, local indexes, secrets, and accidental query data.
6. Record what would need to change before a commercial or public deployment; do not implement that upgrade in this free prototype.

**Deliverables**

- `eval/questions.jsonl` with no sensitive information.
- `eval/run_eval.py` and `docs/evaluation-report.md`.
- Final setup guide, architecture, source list, cost boundaries, limitations, and cleanup instructions.

**Exit criteria**

- Every evaluation citation can be followed to an official source.
- Weak retrieval and unsupported answers are reported rather than hidden.
- Final corpus snapshot and model/index versions are recorded.
- No paid service is needed to run the demonstrated query path.

### Optional Phase 9 — AWS S3 portfolio branch

This is not a prerequisite and must not block the core free build.

1. Recheck AWS account Free plan eligibility and current service terms before creating anything.
2. Create one private bucket only if the account's free-plan controls are clear; block public access and use least privilege.
3. Upload a very small raw-source subset and a metadata-only manifest.
4. Demonstrate manual upload/download, or show S3 as an archive separate from Databricks Free Edition. Do not claim direct integration.
5. Confirm the resources are removed after the exercise and inspect billing for residual resources.

**Exit criteria**

- The README accurately describes the AWS exercise as time limited and optional.
- No public bucket, long-lived access key, paid compute, or unreviewed charge remains.

## 5. Repository deliverables

```text
.
├── README.md
├── docs/
│   ├── full-build-plan.md
│   ├── research-and-cost-plan.md
│   ├── data-sources.md
│   ├── data-quality.md
│   ├── answer-policy.md
│   ├── responsible-use.md
│   └── evaluation-report.md
├── data/
│   ├── manifest.example.csv
│   ├── raw/                  # ignored
│   └── processed/            # ignored
├── notebooks/
│   ├── 01_bronze_ingest.py
│   ├── 02_silver_normalize.py
│   └── 03_gold_chunk.py
├── src/
│   ├── index_corpus.py
│   ├── retrieval.py
│   ├── answer.py
│   └── app.py
├── eval/
│   ├── questions.example.jsonl
│   └── run_eval.py
├── config.example.yaml
├── requirements.txt
└── .gitignore
```

## 6. Indicative schedule

Estimate for one person working part time; corpus parsing quality and local hardware may change the pace.

| Week | Focus | Milestone |
|---|---|---|
| 1 | Scope, machine check, repo skeleton, source manifest | Design and cost boundary frozen |
| 2 | Official source collection and manual review | First corpus snapshot ready |
| 3 | Databricks bronze/silver notebooks and quality checks | Traceable normalized records |
| 4 | Legal-aware chunking and gold export | Audited portable chunk set |
| 5 | Local embeddings, FAISS, retrieval | Search results link to primary sources |
| 6 | Local answer/abstention and interface | End-to-end local demo |
| 7 | Evaluation, documentation, cleanup | Reproducible portfolio release |

If time is limited, use a vertical-slice sequence: one act, two judgments, one Databricks notebook, local retrieval and citations first; then expand corpus and evaluation. Do not add AWS until the vertical slice works.

## 7. Top project risks and mitigations

| Risk | Mitigation |
|---|---|
| Free Edition quotas or feature changes | Keep transformations small, export portable outputs, and check current terms before each major run. |
| Direct S3 integration is unavailable in Free Edition | Use manual transfers; AWS remains optional and separate. |
| PDF parsing loses legal structure | Audit raw and parsed samples; quarantine OCR/scanned failures; preserve source PDF and page reference. |
| Older judgment is misapplied to a new code | Tag law interpreted and show an explicit legacy-law label; do not automate “good law” status. |
| Embedding/LLM output invents law or citations | Ground generation in retrieved chunks, render citations from metadata, and abstain on weak evidence. |
| Computer cannot run a local model | Deliver extractive retrieval mode; do not use a paid API fallback. |
| Corpus rights or terms are unclear | Prefer official primary sources, attribute, omit third-party editorial content, keep the corpus limited, and get review before redistribution/commercial use. |
| AWS or hosted service charges | Keep these services out of the core path; check plan/account controls first; clean up optional resources. |

## 8. Final acceptance checklist

- [ ] Scope remains limited to central criminal law and a small selected set of judgments.
- [ ] Every source has a provenance record and checksum.
- [ ] Commencement, amendment, and legacy-law status are represented accurately or explicitly marked unknown.
- [ ] Databricks outputs are inspectable and exportable.
- [ ] Chunks preserve section/paragraph boundaries and provenance.
- [ ] Local retrieval returns passages, citations, and official URLs.
- [ ] Generation uses only retrieved evidence; insufficient evidence causes abstention.
- [ ] A small evaluation report documents both successes and failures.
- [ ] The interface clearly communicates educational-only status and date/version limits.
- [ ] No secrets, real client facts, raw query logs, or generated indexes are committed.
- [ ] The core query flow has no paid API or cloud dependency.
- [ ] AWS remains optional and any resources are deleted after an AWS exercise.

## 9. Research note

See [research-and-cost-plan.md](research-and-cost-plan.md) for the official-source research, cost analysis, rights/provenance notes, and detailed architecture rationale. Provider limits and legal-source status can change; check the linked official pages again at implementation time.
