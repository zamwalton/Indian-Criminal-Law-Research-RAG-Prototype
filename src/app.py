"""Run with: streamlit run src/app.py"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from answer import ask_ollama, evidence_only_answer, list_ollama_models
from retrieval import create_retriever, apply_confidence_gate, query_scope_warning


ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "processed" / "gold_chunks.jsonl"


@st.cache_data(show_spinner=False)
def load_chunks(path: str, modified: float) -> list[dict[str, Any]]:
    del modified  # Included in the cache key to refresh after rebuilding the corpus.
    rows = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@st.cache_resource(show_spinner="Preparing local search…")
def make_retriever(path: str, modified: float, mode: str):
    return create_retriever(load_chunks(path, modified), mode=mode)


st.set_page_config(page_title="Indian Criminal Law Research Assistant", page_icon="⚖️", layout="wide")
st.title("Indian Criminal Law Research Assistant")
st.caption("Educational prototype · Verify all material against current official sources · Not legal advice")
st.warning(
    "This prototype searches only the documents supplied to its corpus. It may omit amendments, later decisions, "
    "or binding authorities. A retrieved judgment may interpret an earlier code. Verify the original source and current law."
)

if not CHUNKS_PATH.exists():
    st.info("No corpus is indexed yet. Add official source files and complete the setup steps in README.md, then run `python -m src.pipeline`.")
    st.stop()

modified = CHUNKS_PATH.stat().st_mtime
chunks = load_chunks(str(CHUNKS_PATH), modified)
if not chunks:
    st.info("The gold chunk file is empty. Add source documents to the manifest and rebuild the corpus.")
    st.stop()

with st.sidebar:
    st.header("Search settings")
    mode = st.selectbox(
        "Retrieval mode",
        ["auto", "lexical", "embeddings", "pgvector"],
        help="FAISS saves passage vectors locally after its first build; pgvector stores them in the local PostgreSQL database.",
    )
    top_k = st.slider("Evidence passages", min_value=1, max_value=10, value=5)
    generate = st.checkbox("Generate an answer with local Ollama", value=False, help="Uses a model installed in Ollama on this computer. No hosted model is called.")
    model = "qwen2.5:3b"
    if generate:
        try:
            ollama_models = list_ollama_models()
        except RuntimeError:
            ollama_models = []
            st.warning("Could not reach Ollama. Start Ollama to load the installed model list.")

        if st.button("Refresh model list"):
            st.rerun()

        if ollama_models:
            preferred_index = ollama_models.index("qwen2.5:3b") if "qwen2.5:3b" in ollama_models else 0
            model = st.selectbox("Ollama model", ollama_models, index=preferred_index)
        else:
            st.caption("To add a model, run `ollama pull <model-name:tag>` in PowerShell, then refresh this list.")
            model = st.text_input("Ollama model name", value="qwen2.5:3b")
    if st.button("Reload retriever"):
        make_retriever.clear()
        st.rerun()

corpus_types = sorted({str(row.get("document_type", "unknown")) for row in chunks})
st.caption(f"Indexed {len(chunks)} passages · source types: {', '.join(corpus_types)}")
question = st.text_area("Research question", placeholder="Example: What does the supplied corpus say about arrest procedure?", height=100)

if st.button("Search sources", type="primary", disabled=not question.strip()):
    try:
        retriever = make_retriever(str(CHUNKS_PATH), modified, mode)
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()
    if getattr(retriever, "index_cache_hit", False):
        st.caption("Loaded the saved FAISS index; passage embeddings were reused.")
    scope_warning = query_scope_warning(question, chunks)
    if scope_warning:
        st.info(scope_warning)
        results = []
    else:
        with st.spinner("Searching the local corpus…"):
            results = retriever.search(question, top_k=top_k)
        # Conservative prototype threshold; calibrate against reviewed questions.
        results = apply_confidence_gate(results, retriever.backend)
    if not results:
        if not scope_warning:
            st.error(evidence_only_answer(question, results))
    else:
        st.subheader("Answer")
        if generate:
            try:
                st.write(ask_ollama(question, results, model=model))
            except RuntimeError as exc:
                st.warning(f"{exc} The draft was omitted; review the retrieved passages below.")
        else:
            st.write(evidence_only_answer(question, results))
        st.subheader("Retrieved primary-source passages")
        for index, row in enumerate(results, start=1):
            authority = row.get("official_title") or row.get("title") or row.get("source_document_id") or "Source"
            identifier = row.get("section_number") or row.get("neutral_citation") or row.get("section_or_case_id") or "Identifier not recorded"
            title = f"[E{index}] [{row.get('document_type', 'unknown')}] {authority} · {identifier} · score {row['retrieval_score']:.3f}"
            with st.expander(title, expanded=index == 1):
                st.write(row.get("text", ""))
                st.caption(
                    f"Date/version: {row.get('decision_date') or row.get('effective_from') or 'not recorded'} · "
                    f"Law interpreted: {row.get('law_interpreted') or 'not recorded'} · "
                    f"Chunk: {row.get('chunk_id', 'unknown')} · Backend: {row.get('retrieval_backend', 'unknown')}"
                )
                if row.get("source_url"):
                    st.markdown(f"[Open official source]({row['source_url']})")
