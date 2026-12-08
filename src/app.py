"""Run with: streamlit run src/app.py"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.answer import list_ollama_models
from src.retrieval_service import RetrievalService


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
def make_service(path: str, modified: float, mode: str) -> RetrievalService:
    """Cache the shared retrieval service and its local index across app reruns."""
    return RetrievalService(load_chunks(path, modified), mode=mode)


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
    mode = "hybrid"
    developer_mode = os.environ.get("LAWRAG_DEV_MODE", "").strip().lower() in {"1", "true", "yes"}
    if developer_mode:
        st.caption("Developer mode: FAISS and BM25 are deprecated comparison backends.")
        mode = st.selectbox(
            "Developer retrieval backend",
            ["hybrid", "pgvector", "embeddings", "lexical"],
            help="Hybrid is the standard path. Other modes remain for local comparisons.",
        )
    else:
        st.caption("Hybrid search combines PostgreSQL vector search with full-text search.")
    top_k = st.slider("Evidence passages", min_value=1, max_value=10, value=5)
    generate = st.checkbox(
        "Generate an answer with local Ollama",
        value=False,
        help=(
            "Uses a model installed in Ollama on this computer for synthesis. Mapped statute comparisons stay "
            "source-extractive. Exact-section lookups use a structured model draft while the full cited passage "
            "remains below; if the draft misses required conditions, the app shows the exact section instead. "
            "No hosted model is called."
        ),
    )
    check_groundedness = False
    model = "qwen3.5:4b"
    if generate:
        check_groundedness = st.checkbox(
            "Check whether cited passages support each claim",
            value=False,
            help="Runs a second local-model check. Treat its result as a review aid, not legal validation.",
        )
        try:
            ollama_models = list_ollama_models()
        except RuntimeError:
            ollama_models = []
            st.warning("Could not reach Ollama. Start Ollama to load the installed model list.")

        if st.button("Refresh model list"):
            st.rerun()

        if ollama_models:
            preferred_index = ollama_models.index("qwen3.5:4b") if "qwen3.5:4b" in ollama_models else 0
            model = st.selectbox("Ollama model", ollama_models, index=preferred_index)
        else:
            st.caption("To add a model, run `ollama pull <model-name:tag>` in PowerShell, then refresh this list.")
            model = st.text_input("Ollama model name", value="qwen3.5:4b")
    if st.button("Reload retriever"):
        make_service.clear()
        st.rerun()

corpus_types = sorted({str(row.get("document_type", "unknown")) for row in chunks})
st.caption(f"Indexed {len(chunks)} passages · source types: {', '.join(corpus_types)}")
if mode in {"hybrid", "pgvector"}:
    st.caption("Questions, retrieval results, and displayed answers are logged in your local PostgreSQL database. Avoid entering private client details.")
else:
    st.caption("Developer comparison backends do not save query logs. Avoid entering private client details.")
question = st.text_area("Research question", placeholder="Example: What does the supplied corpus say about arrest procedure?", height=100)

if st.button("Search sources", type="primary", disabled=not question.strip()):
    try:
        service = make_service(str(CHUNKS_PATH), modified, mode)
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()
    with st.spinner("Searching the local corpus…"):
        retrieval = service.retrieve(question, {"top_k": top_k})
    if retrieval.index_cache_hit:
        st.caption(f"Loaded saved {retrieval.retriever_used} passage embeddings; only the query was embedded.")
    st.caption(f"Retrieval backend: {retrieval.retriever_used} · confidence gate: {retrieval.gate_decision}")
    if retrieval.comparison_required and retrieval.comparison_complete:
        topics = ", ".join(retrieval.comparison_topics)
        st.caption(f"Comparison coverage: all mapped topics found ({topics}).")
    if retrieval.explicit_section_required and retrieval.explicit_section_complete:
        sections = ", ".join(retrieval.explicit_section_numbers)
        st.caption(f"Exact section lookup: found section(s) {sections} in the named Act.")
    if retrieval.fallback_reason:
        st.warning(retrieval.fallback_reason)
    if retrieval.scope_warning:
        st.info(retrieval.scope_warning)
    else:
        st.subheader("Answer")
        try:
            answer = service.answer(
                question,
                retrieval,
                generate=generate,
                model=model,
                check_groundedness=check_groundedness,
            )
        except RuntimeError as exc:
            st.error(str(exc))
            st.stop()
        if answer.warning:
            st.warning(answer.warning)
        if answer.text:
            st.write(answer.text)
        if answer.groundedness:
            check = answer.groundedness
            if check.get("groundedness_rate") is not None:
                st.caption(
                    "Local-model claim-support estimate: "
                    f"{check['supported_claim_count']}/{check['claim_count']} claims supported "
                    f"({check['groundedness_rate']:.0%}). This is not a legal accuracy check."
                )
            elif check.get("status") == "no_claims":
                st.caption("The local checker did not identify any factual claims to assess.")
            if check.get("claims"):
                with st.expander("Review claim support details"):
                    for claim in check["claims"]:
                        verdict = "Supported by cited text" if claim.get("supported") else "Needs human review"
                        markers = ", ".join(claim.get("evidence_markers") or []) or "No cited passage"
                        st.markdown(f"**{verdict} · {markers}**")
                        st.write(claim.get("claim", ""))
                        if claim.get("reason"):
                            st.caption(claim["reason"])
        if retrieval.accepted_chunks:
            st.subheader("Retrieved primary-source passages")
            st.caption("Collapsed because the answer above may already quote the same evidence.")
            for index, row in enumerate(retrieval.accepted_chunks, start=1):
                authority = row.get("official_title") or row.get("title") or row.get("source_document_id") or "Source"
                identifier = row.get("section_number") or row.get("neutral_citation") or row.get("section_or_case_id") or "Identifier not recorded"
                if row.get("retrieval_route") == "topic_section_map":
                    match_label = f"mapped topic: {row.get('comparison_topic', 'comparison')}"
                elif row.get("retrieval_route") == "explicit_section":
                    match_label = f"requested section: {row.get('requested_section_number', identifier)}"
                else:
                    match_label = f"score {float(row.get('retrieval_score', 0.0)):.3f}"
                title = f"[E{index}] [{row.get('document_type', 'unknown')}] {authority} · {identifier} · {match_label}"
                with st.expander(title, expanded=False):
                    st.write(row.get("text", ""))
                    st.caption(
                        f"Date/version: {row.get('decision_date') or row.get('effective_from') or 'not recorded'} · "
                        f"Law interpreted: {row.get('law_interpreted') or 'not recorded'} · "
                        f"Chunk: {row.get('chunk_id', 'unknown')} · Backend: {row.get('retrieval_backend', 'unknown')}"
                    )
                    if row.get("source_url"):
                        st.markdown(f"[Open official source]({row['source_url']})")
