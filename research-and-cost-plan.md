# Free Build Research: Indian Criminal Law RAG on Databricks and AWS

**Research checked:** 27 October 2026  
**Purpose:** A practical, cost-controlled implementation plan based on the attached prototype brief.  
**Interpretation of “for free”:** No ongoing out-of-pocket charges. Free plans, credits, quotas and availability are provider-controlled and can change. This plan does not promise that a cloud architecture can remain free forever.

## Executive recommendation

Build the learning prototype with **Databricks Free Edition plus local open-source retrieval and generation on your own computer**. Treat AWS S3 as an optional archive/portfolio exercise. The current Databricks Free Edition does not support custom workspace storage locations, and AWS S3 access through standard Databricks Unity Catalog external locations requires AWS-side IAM and a configured AWS-backed workspace. The attached S3-to-Databricks diagram therefore does not fit the dependable $0 path as written.

A zero-recurring-cost version can still demonstrate the intended data engineering and RAG concepts:

1. Manually curate a small set of official statutes and judgments.
2. Upload them to Databricks Free Edition's workspace/default storage or supported catalog storage.
3. Use a notebook for bronze/silver/gold processing and export the clean chunks.
4. Run embeddings, FAISS search, a local model, and a small UI on the user's computer.
5. Keep AWS out of the runtime. If a separate S3 demonstration is desired, use a newly eligible AWS Free plan within its credit/time limits, set a budget alert, and delete the bucket after the exercise.

Databricks Free Edition is a no-cost, personal/non-commercial offering with serverless-only, quota-limited compute. It can suspend compute after quota use; it has no SLA or support. It does not require an AWS cloud account. AWS's new Free plan currently offers up to $200 in credits for up to six months, after which the Free plan closes; that is a time-limited offer, not an evergreen guarantee. The AWS account's eligibility and terms depend on account history. Sources: [Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition), [Databricks Free Edition limits](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations), [AWS Free Tier](https://aws.amazon.com/free/).

## What the attached brief gets right and what needs adjusting

The brief has a strong scope: three central criminal codes, a small manually selected case set, provenance-preserving chunks, abstention, evaluation, and a private/local demo. Keep those choices.

Adjust the infrastructure claims:

- **Databricks + S3 is not a default free integration.** Normal Databricks-on-AWS S3 access requires a bucket, IAM role, Unity Catalog storage credential and external location. Free Edition has its own service-managed storage and explicitly does not support custom workspace storage locations. Do not assume that an AWS bucket can be mounted into Free Edition. Use manual upload/download between the services for a learning demonstration, or run Databricks on AWS only if you have a separately funded/eligible trial and have checked the billable configuration. Sources: [Databricks Free Edition limits](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations), [Databricks S3 external location requirements](https://docs.databricks.com/aws/en/connect/unity-catalog/cloud-storage/s3/s3-external-location-manual).
- **AWS “free” is not perpetual for all services.** New account credits/free-plan eligibility are time limited. S3 has storage, request, and transfer price dimensions; a budget alert warns but should not be treated as a hard spending cap if the account is upgraded to paid. Check the account-specific console before enabling anything. Sources: [AWS Free Tier](https://aws.amazon.com/free/), [S3 pricing](https://aws.amazon.com/s3/pricing/).
- **Databricks Free Edition is for personal and non-commercial use.** It is appropriate for a portfolio-learning prototype, not a commercial legal service. Service limits and outbound network restrictions mean a workflow depending on arbitrary pip downloads or third-party APIs may fail. Start with built-in notebook capabilities and a small manual transfer; verify package availability before designing around it.
- **The attached data model has unrelated fields** (`authors`, `abstract`, `doi`) that do not fit statutes and judgments. Replace them with legal-document fields below.
- **Do not represent the corpus as current law without a version check.** Record effective dates and commencement notifications. The BNS, BNSS and BSA came into force on 1 July 2024, but commencement was not identical for every provision: the BNS commencement notification excluded section 106(2). Source the exact Gazette notifications and amendments with every corpus release.

## Recommended free architecture

```text
Official India Code / e-Gazette / Supreme Court PDFs
                  |
        manual, small, logged selection
                  v
     Local source folder (private; originals)
                  |
        browser upload / small CSV or JSON
                  v
 Databricks Free Edition notebook and default storage
      bronze -> silver -> gold chunk export
                  |
        download CSV/JSON/Parquet
                  v
 Local Python on your own computer
  sentence-transformers -> FAISS -> local model (optional)
                  |
         local Streamlit or CLI demo
```

**Optional AWS learning branch:** upload a small copy of original files to one private S3 bucket, with public access blocked, encryption on, and a simple cleanup date. It is not required by the free workflow and should not be presented as live-integrated with Databricks Free Edition. AWS free credits can offset eligible charges during the offer period, subject to the account's current terms. If strict no-spend is essential, skip AWS entirely.

### Responsibility split

| Component | Free-path choice | Why / caveat |
|---|---|---|
| Original documents | Local folder; optional S3 copy | Local storage has no cloud usage charge. S3 is optional and may consume credits or become billable. |
| Batch transforms | Databricks Free Edition notebook using Spark/Python | No-cost, but quota-limited, serverless-only, and intended for personal use. |
| Durable processed output | Local export; optionally keep a copy in Databricks default/catalog storage | Free Edition owns the storage configuration; export an independent copy regularly. |
| Embeddings | Local `sentence-transformers` model, e.g. `all-MiniLM-L6-v2` | No per-token provider fee; uses the user's CPU/RAM/disk and requires one-time model download. Confirm model license/version before redistribution. |
| Vector index | Local FAISS CPU index, or exact text search for a smallest demo | No managed endpoint fee. Rebuild from gold chunks if the local index is lost. |
| Answer generation | Local Ollama model; or extractive answer mode | No hosted API bill. Quality and speed depend on computer RAM/CPU/GPU. A local model can still hallucinate; citations and abstention remain mandatory. |
| User interface | Local Streamlit app or notebook | No public hosting cost. Do not expose a local development server to the internet. |
| Evaluation | Small hand-labeled JSON/CSV set | Run manually; report retrieval and citation results, not just fluent output. |

If the computer cannot run a local language model, keep a fully free **retrieval-plus-extractive** demo: show top supporting passages, citation metadata, and an “insufficient evidence” result. This preserves a useful end-to-end legal research prototype without a hosted LLM bill.

## Corpus plan and legal provenance

### First release scope

Keep the first snapshot intentionally small:

- The official India Code texts for **Bharatiya Nyaya Sanhita, 2023 (Act 45 of 2023)**, **Bharatiya Nagarik Suraksha Sanhita, 2023 (Act 46 of 2023)**, and **Bharatiya Sakshya Adhiniyam, 2023 (Act 47 of 2023)**.
- Their official commencement and amendment notifications needed to state the effective position.
- Around 8–15 Supreme Court decisions selected manually for topics such as arrest, bail, FIR/investigation, confessions, circumstantial evidence, fair trial, and sentencing. Use the Supreme Court's own judgment search and download pages. Keep old-code judgments explicitly tagged as legacy-law authorities; do not silently treat a decision interpreting the IPC/CrPC/Indian Evidence Act as deciding the corresponding new-code provision.
- For transitional-law questions, include only the relevant repealed-code text and savings/transitional provisions needed to explain the issue. Expand later, with explicit coverage notes.

India Code records Act numbers and dates and provides official act pages/files. The BNS record identifies Act 45 of 2023 and enforcement from 1 July 2024; use each act's own record and the Gazette for authoritative commencement/amendment status. Sources: [BNS India Code record](https://www.indiacode.nic.in/indiacode/handle/123456789/20062?view_type=search), [India Code search showing all three codes](https://www.indiacode.nic.in/indiacode/handle/123456789/1362/simple-search?filter_value_1=Home+Affairs&filter_type_1=equals&filter_field_1=ministry), [e-Gazette](https://egazette.gov.in/), [Supreme Court judgment portal](https://www.sci.gov.in/judgements/).

### Rights and reuse handling

- The Supreme Court website policy permits reproduction of its website contents with prominent acknowledgement, but excludes third-party copyrighted material from that permission and warns that website contents should not be treated as a statement of law. Attribute each item and keep its source link. Source: [Supreme Court website policies](https://www.sci.gov.in/website-policies/).
- Section 52(1)(q)(iv) of the Copyright Act, 1957 lists reproduction/publication of a court judgment or order as an act not constituting infringement unless the court prohibits it. This does not automatically clear third-party headnotes, editorial summaries, annotations, or scanned compilations. Prefer judgment text from the court itself and omit commercial reporters' headnotes. Source: [Copyright Act, section 52](https://copyright.gov.in/Copyright_Act_1957/chapter_xi.html).
- India Code says its content is provided by government ministries/departments, but the cited act pages do not provide a blanket open-data license for every file or embedded item. Keep the use educational and limited, attribute the source, store only the necessary corpus, and inspect the source file/page terms. For public redistribution or commercial use, obtain appropriate legal review/permission where rights are unclear.
- Keep an `rights_status` value for every source: `official_source_terms_checked`, `court_judgment_section_52_candidate`, `third_party_material_excluded`, or `needs_review`. A “candidate” label is intentionally not a legal conclusion.

### Required metadata

One source record should include:

```text
source_document_id, document_type, official_title, act_number, section_or_case_id,
court, case_number, neutral_citation, decision_date, bench_if_available,
source_url, source_host, source_file, downloaded_at, content_sha256,
source_version_or_snapshot, effective_from, effective_to,
commencement_or_amendment_note, jurisdiction, rights_status,
parse_status, parse_warning
```

Each chunk also carries `chunk_id`, `source_document_id`, `chunk_index`, `heading`, `section_number`, `paragraph_number` (when available), `text`, `chunker_version`, `embedding_model_id`, and `created_at`. Leave unknown fields null. Keep statutes and judgments in separate tables or clearly separated document types.

### Curating cases safely

For each judgment, manually record court, decision date, case title, case number and neutral citation if shown in the official PDF, source PDF URL, and the law provisions actually interpreted. Do not infer a neutral citation from a third-party site. A judgment should be tagged with the statute version it interprets (for example, IPC/CrPC/IEA versus BNS/BNSS/BSA), outcome status if verified, and a warning that later cases may limit or distinguish it. Do not attempt an automatic “good law” badge in v1.

## Implementation sequence

### Phase 0 — cost and access setup

1. Use Databricks Free Edition, not a paid AWS-backed Databricks trial/workspace.
2. Confirm the workspace page says Free Edition and read its current usage/retention terms.
3. If creating AWS at all, first check eligibility and plan in the AWS signup/account console. Stay on the Free plan; do not enable paid-only services or upgrade. Set billing alerts before uploading. A notification is not a compute kill switch.
4. Make a small local working directory and a source manifest. Never put secrets, real client facts, or personal case-file data in the demo.

### Phase 1 — collect the first corpus

1. Download the three acts from their India Code pages and relevant commencement/amendment notifications from e-Gazette.
2. Manually download a small set of official Supreme Court judgments.
3. Save the untouched original file, the canonical source URL, a download timestamp, and SHA-256 checksum in the manifest.
4. Review the PDF text extraction quality; quarantine scanned/garbled files instead of silently indexing OCR mistakes.

### Phase 2 — Databricks processing

1. Upload a few files or a manifest to Free Edition's supported storage. Do not configure a custom S3 location.
2. Bronze: one record per input file, raw text where permitted, file checksum, source link, ingest time and parse status.
3. Silver: normalized text and legal metadata. Preserve section headings, section numbers, paragraph boundaries, and document type. Deduplicate by checksum, not title alone.
4. Gold: section-based chunks for legislation and paragraph-based chunks for judgments. Start around 400–700 words per chunk with a small overlap only where needed; avoid splitting a section's proviso or explanation away from its rule. Chunking size is a parameter to evaluate, not a legal standard.
5. Export gold data to CSV/JSON/Parquet and keep a local copy. Record notebook and dataset versions.

### Phase 3 — local retrieval and answers

1. Install Python and pinned, license-reviewed packages locally. Use a compact CPU sentence embedding model and FAISS; cache vectors by `(content_sha256, embedding_model_id)`.
2. For each question, retrieve a small top-k set, deduplicate adjacent chunks, and retain the exact chunk IDs and source URLs.
3. Local model prompt: answer only from evidence; distinguish statutory text from a court's interpretation; cite every material claim with act/section or case/citation plus source link; state the relevant date/version; abstain if the retrieved text does not answer the question.
4. Display the retrieved passages and links next to the answer so a reader can check the output.
5. If local generation is too slow, switch to extractive mode. Do not silently fall back to an unapproved paid API.

### Phase 4 — evaluate and document

Build 20–30 hand-reviewed questions, including:

- A direct question answerable from one statutory section.
- A procedural question with an answer in BNSS.
- A question needing a BSA provision and a separate judgment.
- A question whose only apparent authority interprets repealed law.
- A cross-act question where the answer depends on dates/commencement.
- Unanswerable and underspecified questions that must trigger abstention.

Record Recall@5, citation resolution rate, citation support by manual review, abstention behavior, parse failures, model/index version, and local latency. State that the tiny set is a smoke evaluation, not proof of legal accuracy.

## Suggested repository structure

```text
indian-criminal-law-rag/
  README.md
  docs/
    research-and-cost-plan.md
    data-sources.md
    evaluation.md
  data/
    manifest.example.csv
    raw/                 # gitignored; user-curated originals
    processed/           # gitignored; exports and indexes
  notebooks/
    01_bronze_ingest.py
    02_silver_normalize.py
    03_gold_chunk.py
  src/
    retrieval.py
    answer.py
    app.py
  eval/
    questions.example.jsonl
  config.example.yaml
  requirements.txt
  .gitignore
```

Commit only code, example metadata, documentation, and evaluation question templates that do not reproduce substantial protected content. Keep raw legal documents, vectors, generated indexes, credentials, and user queries out of Git by default.

## Cost controls and free boundary

### Strict $0 recurring setup

- Databricks Free Edition: no Databricks charge under its current free offer, but fair-use limits, feature restrictions, and terms apply.
- Local Python, model weights, index, and UI: no service bill; uses local resources and storage.
- No hosted embedding API, hosted LLM, Databricks paid serving, Vector Search, AWS compute, NAT Gateway, managed database, or public hosting.
- No AWS required for functionality.

### Optional AWS demonstration

- Use S3 only for a tiny static source archive while the account's new-customer Free plan/credits apply.
- Keep the bucket private and Block Public Access enabled; avoid replication, versioning on large files, access logging buckets, and high request loops for the small demo.
- Put an explicit cleanup date in the README and remove the bucket/objects when finished. Verify no other billable resources were created.
- If a hard $0 invoice is required, do not create AWS resources. AWS credits are promotional value, not a guarantee of no later bill, and the offer closes after six months or credit exhaustion.

### Cost exclusions to watch

The most likely accidental charges arise from a paid Databricks trial on AWS (workspace/compute and cloud infrastructure), AWS compute/networking, S3 requests/storage after free credits, hosted model/embedding APIs, and public hosting. Free Edition quota exhaustion can stop work rather than charge for an overage, but confirm current terms. Do not rely on a usage alert to stop resources automatically.

## Definition of done for the free version

- Three new-code statutes and a small set of official judgments are indexed with provenance and version tags.
- Databricks Free Edition creates inspectable bronze, silver, and gold outputs.
- Every retrieved chunk links to an original source and states statute versus judgment.
- A local query returns relevant passages and verifiable citations, or an explicit abstention.
- Legacy-code cases are visibly distinguished from new-code statutory text.
- A small evaluation report and known limitations are published.
- No paid API or always-on cloud resource is required to demonstrate the working system.
- AWS is either omitted or explicitly labeled as an optional, time-limited credits exercise.

## Official references checked

- [Databricks Free Edition overview](https://docs.databricks.com/aws/en/getting-started/free-edition)
- [Databricks Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)
- [Databricks S3 external location setup and AWS prerequisites](https://docs.databricks.com/aws/en/connect/unity-catalog/cloud-storage/s3/s3-external-location-manual)
- [AWS Free Tier and plans](https://aws.amazon.com/free/)
- [AWS Free Tier FAQ](https://aws.amazon.com/free/free-tier-faqs/)
- [Amazon S3 pricing](https://aws.amazon.com/s3/pricing/)
- [India Code BNS official record](https://www.indiacode.nic.in/indiacode/handle/123456789/20062?view_type=search)
- [India Code central legislation search](https://www.indiacode.nic.in/indiacode/handle/123456789/1362/simple-search?filter_value_1=Home+Affairs&filter_type_1=equals&filter_field_1=ministry)
- [e-Gazette of India](https://egazette.gov.in/)
- [Supreme Court of India judgments](https://www.sci.gov.in/judgements/)
- [Supreme Court website policies and copyright policy](https://www.sci.gov.in/website-policies/)
- [Copyright Act, 1957, Chapter XI / Section 52](https://copyright.gov.in/Copyright_Act_1957/chapter_xi.html)

*This document is project research and engineering guidance, not legal advice. Source status and reuse rights should be checked against the live official materials at the time of each corpus release.*
