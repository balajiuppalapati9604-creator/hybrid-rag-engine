"""
Streamlit Web UI for the Hybrid RAG Document Engine (Zero API Keys).
Reuses HybridRAGEngine from rag_engine.py (BM25 + all-MiniLM-L6-v2 + RRF).
"""
import hashlib
import html
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import streamlit as st

from rag_engine import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_COMPAT_BASE_URL,
    DEFAULT_OPENAI_COMPAT_MODEL,
    HAS_FITZ,
    HAS_ST,
    HybridRAGEngine,
    clean_extracted_text,
    detect_garbled_text,
    extract_pdf_text,
    extract_pdf_with_gemini,
    generate_answer_with_gemini,
    generate_answer_with_ollama,
    generate_answer_with_openai_compat,
    get_ollama_models,
    load_documents,
)

if HAS_ST:
    from sentence_transformers import SentenceTransformer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DOCS_DIR = os.path.join(APP_DIR, "sample_docs")
MODEL_NAME = "all-MiniLM-L6-v2"

SEARCH_MODE_MAP = {
    "Hybrid (RRF)": "hybrid",
    "BM25 only": "bm25",
    "Vector only": "vector",
}

SAMPLE_QUERIES = [
    ("Reciprocal Rank Fusion?", "Why use Reciprocal Rank Fusion?"),
    ("BM25 vs Vector?", "When does BM25 perform better than vector search?"),
    ("Why MiniLM on 8 GB RAM?", "Why is all-MiniLM-L6-v2 good for an 8 GB RAM laptop?"),
]

MODE_METRIC_LABEL = {
    "hybrid": "Hybrid (RRF)",
    "bm25": "BM25",
    "vector": "Vector",
}

HIGHLIGHT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "the",
    "this", "that", "to", "was", "what", "when", "where", "which",
    "who", "why", "with",
}

st.set_page_config(
    page_title="Hybrid RAG Engine",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1080px;
}
.hero-wrap {
    margin-bottom: 1.25rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0 0 0.3rem 0;
    line-height: 1.2;
}
.hero-subtitle {
    opacity: 0.78;
    font-size: 0.98rem;
    margin: 0 0 0.75rem 0;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.info-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    border: 1px solid rgba(128, 128, 128, 0.28);
    background: rgba(128, 128, 128, 0.08);
}
[data-testid="stMetricValue"] {
    font-size: 1.55rem;
}
.answer-card {
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-left: 4px solid #10b981;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    margin: 0.65rem 0 1rem 0;
    background: rgba(16, 185, 129, 0.06);
}
.answer-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
    font-size: 0.82rem;
    font-weight: 700;
    color: #10b981;
}
.answer-body {
    font-size: 0.96rem;
    line-height: 1.58;
    margin: 0;
    white-space: pre-wrap;
}
.citation-card {
    border: 1px solid rgba(128, 128, 128, 0.24);
    border-left: 4px solid #3b82f6;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.85rem;
    background: rgba(128, 128, 128, 0.045);
}
.citation-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}
.citation-left {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.8rem;
    height: 1.55rem;
    padding: 0 0.45rem;
    border-radius: 6px;
    background: rgba(59, 130, 246, 0.16);
    color: #3b82f6;
    font-weight: 700;
    font-size: 0.78rem;
}
.source-chip {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.84rem;
    font-weight: 600;
    padding: 0.18rem 0.55rem;
    border-radius: 6px;
    border: 1px solid rgba(128, 128, 128, 0.26);
    background: rgba(128, 128, 128, 0.08);
}
.score-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}
.metric-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.18rem 0.52rem;
    border-radius: 999px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.07);
}
.metric-pill.rrf {
    border-color: rgba(59, 130, 246, 0.35);
    background: rgba(59, 130, 246, 0.12);
    color: #3b82f6;
}
.metric-pill.bm25 {
    border-color: rgba(16, 185, 129, 0.35);
    background: rgba(16, 185, 129, 0.12);
    color: #10b981;
}
.metric-pill.vector {
    border-color: rgba(139, 92, 246, 0.35);
    background: rgba(139, 92, 246, 0.12);
    color: #8b5cf6;
}
.citation-body {
    font-size: 0.94rem;
    line-height: 1.58;
    margin: 0;
    white-space: pre-wrap;
    word-break: break-word;
}
.citation-body mark {
    background: rgba(250, 204, 21, 0.32);
    color: inherit;
    padding: 0.02rem 0.16rem;
    border-radius: 3px;
}
.empty-state {
    border: 1px dashed rgba(128, 128, 128, 0.35);
    border-radius: 12px;
    padding: 1.75rem 1.25rem;
    text-align: center;
    opacity: 0.85;
    margin-top: 0.75rem;
}
.sidebar-file {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    padding: 0.18rem 0;
    opacity: 0.88;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=f"Loading embedding model ({MODEL_NAME}, ~80 MB)...")
def load_embedding_model(model_name: str = MODEL_NAME):
    """Load the sentence-transformer model once and share it across reruns."""
    if not HAS_ST:
        return None
    return SentenceTransformer(model_name)


@st.cache_data(show_spinner=False)
def extract_uploaded_doc(name: str, data: bytes) -> Dict[str, str]:
    """Extract and clean text from an uploaded .txt, .md, or .pdf file."""
    ext = os.path.splitext(name)[1].lower()
    if ext in {".txt", ".md"}:
        text = clean_extracted_text(data.decode("utf-8", errors="ignore"))
    elif ext == ".pdf":
        text = extract_pdf_text(data)
    else:
        text = ""
    return {"source": name, "text": text}


@st.cache_data(ttl=30, show_spinner=False)
def detect_ollama_models_cached() -> List[str]:
    return get_ollama_models(timeout=1.5)


@st.cache_data(show_spinner=False)
def load_sample_docs_cached(folder: str, folder_sig: Tuple[Tuple[str, float, int], ...]) -> List[Dict[str, str]]:
    """Read documents from sample_docs/, invalidated when files change."""
    del folder_sig
    if not os.path.isdir(folder):
        return []
    return load_documents(folder)


def get_folder_signature(folder: str) -> Tuple[Tuple[str, float, int], ...]:
    if not os.path.isdir(folder):
        return ()
    entries = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            stat = os.stat(path)
            entries.append((name, stat.st_mtime, stat.st_size))
    return tuple(entries)


def compute_docs_signature(docs: List[Dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for doc in docs:
        digest.update(doc["source"].encode("utf-8", errors="ignore"))
        digest.update(b"\0")
        digest.update(doc["text"].encode("utf-8", errors="ignore"))
        digest.update(b"\0")
    return digest.hexdigest()


def get_or_build_engine(
    docs: List[Dict[str, str]],
    chunk_size: int,
    overlap: int,
    need_embeddings: bool,
) -> Optional[HybridRAGEngine]:
    """Keep only the active HybridRAGEngine in session_state to minimize RAM usage."""
    if not docs:
        st.session_state.pop("rag_engine_state", None)
        return None

    docs_sig = compute_docs_signature(docs)
    base_key = (docs_sig, chunk_size, overlap)
    cached = st.session_state.get("rag_engine_state")

    if cached is not None and cached["base_key"] == base_key:
        engine: HybridRAGEngine = cached["engine"]
        if not need_embeddings or engine.use_embeddings:
            return engine

    embedding_model = load_embedding_model(MODEL_NAME) if (need_embeddings and HAS_ST) else None
    engine = HybridRAGEngine(
        documents=docs,
        model_name=MODEL_NAME,
        use_embeddings=bool(need_embeddings and embedding_model is not None),
        chunk_size=chunk_size,
        overlap=overlap,
        embedding_model=embedding_model,
    )
    st.session_state["rag_engine_state"] = {
        "base_key": base_key,
        "engine": engine,
    }
    return engine


def highlight_query_terms(text: str, query: str) -> str:
    """Safely HTML-escape chunk text and highlight whole-word matching query tokens."""
    escaped = html.escape(text)
    terms = sorted(
        {
            t
            for t in re.findall(r"[A-Za-z0-9_-]+", query)
            if len(t) >= 2 and t.lower() not in HIGHLIGHT_STOPWORDS
        },
        key=len,
        reverse=True,
    )
    if not terms:
        return escaped
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
    return pattern.sub(r"<mark>\1</mark>", escaped)


def render_citation_card(rank: int, hit: Dict, mode_key: str, query: str) -> None:
    chunk_id = html.escape(str(hit.get("id", "unknown#chunk1")))
    rrf_score = hit.get("rrf_score", 0.0)
    bm25_rank = hit.get("bm25_rank")
    bm25_score = hit.get("bm25_score")
    vector_rank = hit.get("vector_rank")
    vector_score = hit.get("vector_score")

    pills = [f'<span class="metric-pill rrf" title="Reciprocal Rank Fusion score">RRF {rrf_score:.4f}</span>']

    if mode_key == "hybrid":
        if bm25_rank is not None:
            bm25_tip = f"BM25 lexical score: {bm25_score:.4f}" if bm25_score is not None else "BM25 rank"
            pills.append(f'<span class="metric-pill bm25" title="{bm25_tip}">BM25 #{bm25_rank}</span>')
        if vector_rank is not None:
            vec_tip = f"Cosine similarity: {vector_score:.4f}" if vector_score is not None else "Vector rank"
            pills.append(f'<span class="metric-pill vector" title="{vec_tip}">Vector #{vector_rank}</span>')
    elif mode_key == "bm25":
        if bm25_rank is not None:
            pills.append(f'<span class="metric-pill bm25">BM25 #{bm25_rank}</span>')
        if bm25_score is not None:
            pills.append(f'<span class="metric-pill">Score {bm25_score:.2f}</span>')
    elif mode_key == "vector":
        if vector_rank is not None:
            pills.append(f'<span class="metric-pill vector">Vector #{vector_rank}</span>')
        if vector_score is not None:
            pills.append(f'<span class="metric-pill">Cosine {vector_score:.4f}</span>')

    highlighted_text = highlight_query_terms(hit.get("text", ""), query)
    pills_html = "".join(pills)

    st.markdown(
        f"""
        <div class="citation-card">
            <div class="citation-header">
                <div class="citation-left">
                    <span class="rank-badge">#{rank}</span>
                    <span class="source-chip">{chunk_id}</span>
                </div>
                <div class="score-group">{pills_html}</div>
            </div>
            <p class="citation-body">{highlighted_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-title">🔎 Hybrid RAG Document Engine</div>
            <p class="hero-subtitle">
                Local keyword + semantic retrieval combining <strong>BM25</strong>,
                <strong>all-MiniLM-L6-v2</strong> embeddings, and
                <strong>Reciprocal Rank Fusion (RRF)</strong> with chunk-level citations.
            </p>
            <div class="pill-row">
                <span class="info-pill">Zero API Keys</span>
                <span class="info-pill">Runs Locally on CPU</span>
                <span class="info-pill">~80 MB Embedding Model</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Sidebar Controls ----
    with st.sidebar:
        st.header("Retrieval Settings")

        include_samples = st.toggle(
            "Include sample_docs/",
            value=True,
            help="Automatically load documents from the project's sample_docs/ folder.",
        )

        search_mode_label = st.radio(
            "Search mode",
            options=list(SEARCH_MODE_MAP.keys()),
            index=0,
            help="Hybrid fuses BM25 and dense vector rankings via RRF (k=60).",
        )
        mode_key = SEARCH_MODE_MAP[search_mode_label]

        top_k = st.slider("Top-K results", min_value=1, max_value=10, value=3, step=1)

        st.divider()
        st.subheader("Chunking")
        chunk_size = st.slider(
            "Chunk size (chars)",
            min_value=100,
            max_value=1000,
            value=250,
            step=25,
        )
        max_overlap = min(300, chunk_size - 25)
        default_overlap = min(50, max_overlap)
        chunk_overlap = st.slider(
            "Chunk overlap (chars)",
            min_value=0,
            max_value=max_overlap,
            value=default_overlap,
            step=10,
        )

        summary_container = st.container()

        # ---- Optional Local Answer Generation (Ollama, zero API keys) ----
        ollama_models = detect_ollama_models_cached()
        selected_ollama_model: Optional[str] = None
        auto_answer = False
        st.divider()
        st.subheader("Local Answer (Ollama)")
        if ollama_models:
            default_idx = (
                ollama_models.index(DEFAULT_OLLAMA_MODEL)
                if DEFAULT_OLLAMA_MODEL in ollama_models
                else 0
            )
            selected_ollama_model = st.selectbox(
                "Model",
                options=ollama_models,
                index=default_idx,
                help="Runs locally via Ollama with zero external API keys.",
            )
            auto_answer = st.toggle(
                "Auto-generate answer on search",
                value=False,
                help="Off by default so retrieval stays fast (~20 ms). You can also click Generate Answer below results.",
            )
        else:
            st.caption("Ollama not detected on `localhost:11434`. Retrieval works standalone.")

        # ---- Optional Cloud / API Mode (strictly opt-in, session memory only) ----
        st.divider()
        st.subheader("Optional Cloud / API Mode")
        cloud_provider = st.selectbox(
            "Provider",
            options=["None (Local Only)", "Gemini API", "OpenAI-compatible API"],
            index=0,
            help="Default is 100% local with zero API keys. Keys stay in session memory only and are never saved to disk.",
        )

        cloud_api_key = ""
        cloud_model = ""
        cloud_base_url = DEFAULT_OPENAI_COMPAT_BASE_URL
        cloud_consent = False
        cloud_ocr_fallback = False

        if cloud_provider != "None (Local Only)":
            cloud_api_key = st.text_input(
                "API Key (session only)",
                type="password",
                key="cloud_api_key_input",
                placeholder="Paste key (kept in memory only)",
                help="Stored only in st.session_state for this browser session. Never written to disk, .env, logs, or Git.",
            ).strip()

            if cloud_provider == "Gemini API":
                cloud_model = st.text_input(
                    "Gemini model",
                    value=DEFAULT_GEMINI_MODEL,
                    key="gemini_model_input",
                ).strip() or DEFAULT_GEMINI_MODEL
            else:
                cloud_base_url = st.text_input(
                    "Base URL",
                    value=DEFAULT_OPENAI_COMPAT_BASE_URL,
                    key="openai_base_url_input",
                    help="Works with OpenAI, Groq (https://api.groq.com/openai/v1), OpenRouter, etc.",
                ).strip() or DEFAULT_OPENAI_COMPAT_BASE_URL
                cloud_model = st.text_input(
                    "Model",
                    value=DEFAULT_OPENAI_COMPAT_MODEL,
                    key="openai_model_input",
                ).strip() or DEFAULT_OPENAI_COMPAT_MODEL

            st.warning(
                "Privacy notice: Enabling cloud mode sends retrieved chunks "
                "(or PDFs if OCR fallback is enabled) to an external API. "
                "Do **not** send sensitive personal IDs, financial records, or confidential files."
            )
            cloud_consent = st.checkbox(
                "I opt in to sending selected text/files externally",
                value=False,
                key="cloud_external_consent",
            )

            if cloud_provider == "Gemini API":
                cloud_ocr_fallback = st.toggle(
                    "Gemini OCR fallback for scanned/garbled PDFs",
                    value=False,
                    disabled=not (cloud_api_key and cloud_consent),
                    help="Only used when a PDF has no extractable text or garbled glyphs, and only with consent enabled.",
                )

            if cloud_api_key:
                def _clear_cloud_key() -> None:
                    st.session_state["cloud_api_key_input"] = ""
                    st.session_state["cloud_external_consent"] = False
                    st.session_state.pop("cloud_ocr_cache", None)
                    st.session_state.pop("generated_answer_state", None)

                st.button("Clear API key", on_click=_clear_cloud_key, width="stretch")

    cloud_ready = bool(
        cloud_provider != "None (Local Only)"
        and cloud_api_key
        and cloud_consent
    )

    # ---- Document Upload ----
    uploaded_files = st.file_uploader(
        "Upload documents (.pdf, .txt, .md)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Drag and drop one or more files. Files stay in memory on this machine unless Cloud Mode is opted in.",
    )

    all_docs: List[Dict[str, str]] = []
    empty_files: List[str] = []
    garbled_files: List[str] = []
    ocr_cache: Dict[Tuple[str, str, str], str] = st.session_state.setdefault("cloud_ocr_cache", {})

    if include_samples:
        sample_sig = get_folder_signature(SAMPLE_DOCS_DIR)
        all_docs.extend(load_sample_docs_cached(SAMPLE_DOCS_DIR, sample_sig))

    if uploaded_files:
        for uf in uploaded_files:
            raw_bytes = uf.getvalue()
            try:
                doc = extract_uploaded_doc(uf.name, raw_bytes)
            except Exception as exc:
                st.warning(f"Could not read **{uf.name}**: {exc}")
                continue

            is_pdf = uf.name.lower().endswith(".pdf")
            is_empty = not doc["text"].strip()
            is_garbled = is_pdf and not is_empty and detect_garbled_text(doc["text"])

            # Optional Gemini OCR fallback for scanned or garbled PDFs (strictly opt-in)
            if is_pdf and (is_empty or is_garbled) and cloud_provider == "Gemini API" and cloud_ready and cloud_ocr_fallback:
                file_hash = hashlib.sha256(raw_bytes).hexdigest()
                ocr_key = (uf.name, file_hash, cloud_model)
                ocr_text = ocr_cache.get(ocr_key)
                if ocr_text is None:
                    try:
                        with st.spinner(f"Running Gemini OCR fallback on {uf.name}..."):
                            ocr_text = extract_pdf_with_gemini(
                                raw_bytes,
                                api_key=cloud_api_key,
                                model=cloud_model,
                            )
                        if ocr_text.strip():
                            ocr_cache[ocr_key] = ocr_text
                    except Exception as exc:
                        st.warning(f"Gemini OCR fallback failed for **{uf.name}**: {exc}. Keeping local extraction.")
                        ocr_text = ""

                if ocr_text and ocr_text.strip():
                    doc = {"source": uf.name, "text": ocr_text}
                    is_empty = False
                    is_garbled = False
                    st.success(f"Extracted text from **{uf.name}** via Gemini OCR fallback (`{cloud_model}`).")

            if is_empty:
                empty_files.append(uf.name)
            else:
                if is_garbled:
                    garbled_files.append(uf.name)
                all_docs.append(doc)

        if include_samples:
            st.info(
                "Searching both your uploaded file(s) and `sample_docs/`. "
                "Turn off **Include sample_docs/** in the sidebar to search only your uploads."
            )

    if empty_files:
        ocr_hint = (
            " Enable **Gemini OCR fallback** in the sidebar if you consent to external processing."
            if cloud_provider == "Gemini API" and cloud_ready
            else " (Scanned PDFs without embedded text require OCR or the optional Gemini OCR fallback.)"
        )
        st.warning(
            "No extractable text found in: "
            + ", ".join(f"`{name}`" for name in empty_files)
            + f".{ocr_hint}"
        )

    if garbled_files:
        extractor_hint = (
            "This PDF may use custom/regional font encodings that cannot be decoded cleanly as text; OCR gives more accurate results."
            if HAS_FITZ
            else "Bilingual/regional PDFs (like scanned/custom-font ID cards) often use font encodings that `pypdf` extracts poorly. Install `pymupdf` or use OCR for cleaner extraction."
        )
        st.warning(
            "Garbled characters detected in "
            + ", ".join(f"`{name}`" for name in garbled_files)
            + f". {extractor_hint}"
        )

    # Filter out any blank documents before indexing
    all_docs = [d for d in all_docs if d["text"].strip()]

    # ---- Build / Reuse HybridRAGEngine ----
    need_embeddings = mode_key in {"hybrid", "vector"}
    engine: Optional[HybridRAGEngine] = None
    engine_error: Optional[str] = None

    if need_embeddings and not HAS_ST:
        if mode_key == "vector":
            engine_error = (
                "`sentence-transformers` is not installed, so **Vector only** mode is unavailable. "
                "Install it from `requirements.txt` or switch to **BM25 only**."
            )
        else:
            st.info(
                "`sentence-transformers` is not installed — falling back to **BM25 only** "
                "inside Hybrid mode."
            )

    if all_docs and engine_error is None:
        try:
            with st.spinner("Indexing document chunks..."):
                engine = get_or_build_engine(
                    docs=all_docs,
                    chunk_size=chunk_size,
                    overlap=chunk_overlap,
                    need_embeddings=need_embeddings,
                )
        except Exception as exc:
            engine_error = f"Failed to index documents: {exc}"

    # ---- Sidebar Index Summary ----
    with summary_container:
        st.divider()
        st.subheader("Index Summary")
        if engine is not None:
            col_a, col_b = st.columns(2)
            col_a.metric("Documents", len(all_docs))
            col_b.metric("Chunks", len(engine.chunks))

            if engine.use_embeddings:
                st.caption(f"Vector index: `{MODEL_NAME}` (cached)")
            elif HAS_ST and mode_key == "bm25":
                st.caption("Vector index: lazy (not loaded in BM25 mode)")
            else:
                st.caption("Vector index: unavailable (BM25 fallback)")

            unique_sources = list(dict.fromkeys(d["source"] for d in all_docs))
            with st.expander(f"Indexed files ({len(unique_sources)})", expanded=False):
                for src in unique_sources:
                    st.markdown(
                        f'<div class="sidebar-file">• {html.escape(src)}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("No documents indexed yet.")

    if engine_error:
        st.error(engine_error)
        return

    if not all_docs or engine is None:
        st.markdown(
            """
            <div class="empty-state">
                <strong>No documents loaded.</strong><br/>
                Upload one or more <code>.pdf</code>, <code>.txt</code>, or <code>.md</code> files above,
                or turn on <strong>Include sample_docs/</strong> in the sidebar.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ---- Search Form ----
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""

    with st.form("search_form", clear_on_submit=False):
        q_col, btn_col = st.columns([5, 1])
        with q_col:
            query = st.text_input(
                "Ask a question or search keywords",
                key="query_input",
                placeholder="e.g., How does Reciprocal Rank Fusion combine rankings?",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button("Search", type="primary", width="stretch")

    # Quick-try example pills when sample_docs/ is active
    def _set_example(example_text: str) -> None:
        st.session_state["query_input"] = example_text
        st.session_state["run_example_search"] = True

    if include_samples:
        ex_cols = st.columns(len(SAMPLE_QUERIES))
        for col, (label, sample_q) in zip(ex_cols, SAMPLE_QUERIES):
            col.button(
                label,
                key=f"ex_{hashlib.md5(sample_q.encode()).hexdigest()[:8]}",
                on_click=_set_example,
                args=(sample_q,),
                help=sample_q,
                width="stretch",
            )

    run_example = st.session_state.pop("run_example_search", False)
    active_query = query.strip()

    if submitted or run_example or active_query:
        if not active_query:
            st.warning("Enter a search query to retrieve matching chunks.")
            return

        start = time.perf_counter()
        results = engine.search(active_query, top_k=top_k, mode=mode_key)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Results", len(results))
        m2.metric("Mode", MODE_METRIC_LABEL.get(mode_key, search_mode_label))
        m3.metric("Latency", f"{elapsed_ms:.1f} ms")
        m4.metric("Total Chunks", len(engine.chunks))

        # ---- Grounded Answer Generation (Optional Cloud API or Local Ollama) ----
        active_gen_backend: Optional[Tuple[str, str]] = None
        if cloud_ready:
            active_gen_backend = (cloud_provider, cloud_model)
        elif selected_ollama_model:
            active_gen_backend = ("local Ollama", selected_ollama_model)

        if cloud_provider != "None (Local Only)" and not cloud_ready:
            st.caption(
                "Cloud mode is paused: enter an API key in the sidebar and check the external opt-in box to enable it "
                "(local retrieval remains active)."
            )

        if active_gen_backend is not None:
            backend_label, backend_model = active_gen_backend
            ans_key = (
                active_query,
                mode_key,
                tuple(h["id"] for h in results),
                backend_label,
                backend_model,
                cloud_base_url if cloud_provider == "OpenAI-compatible API" and cloud_ready else "",
            )
            cached_ans = st.session_state.get("generated_answer_state")
            generate_clicked = st.button(
                f"Generate Answer ({backend_label}: {backend_model})",
                key="gen_answer_btn",
                help="Synthesizes a direct answer strictly from the retrieved chunks above.",
            )

            should_generate = generate_clicked or (
                auto_answer and backend_label == "local Ollama" and (cached_ans is None or cached_ans["key"] != ans_key)
            )
            if should_generate:
                answer_text = None
                used_label = backend_label
                used_model = backend_model

                if cloud_ready:
                    try:
                        with st.spinner(f"Generating grounded answer via {cloud_provider} ({cloud_model})..."):
                            if cloud_provider == "Gemini API":
                                answer_text = generate_answer_with_gemini(
                                    active_query,
                                    results,
                                    api_key=cloud_api_key,
                                    model=cloud_model,
                                )
                            else:
                                answer_text = generate_answer_with_openai_compat(
                                    active_query,
                                    results,
                                    api_key=cloud_api_key,
                                    base_url=cloud_base_url,
                                    model=cloud_model,
                                )
                    except Exception as exc:
                        st.warning(f"Cloud API call failed ({exc}). Falling back to local mode.")
                        if selected_ollama_model:
                            try:
                                with st.spinner(f"Falling back to local Ollama ({selected_ollama_model})..."):
                                    answer_text = generate_answer_with_ollama(
                                        active_query,
                                        results,
                                        model=selected_ollama_model,
                                        timeout=180.0,
                                    )
                                used_label = "local Ollama (fallback)"
                                used_model = selected_ollama_model
                            except Exception as ollama_exc:
                                st.error(f"Local Ollama fallback also failed: {ollama_exc}")
                elif selected_ollama_model:
                    try:
                        with st.spinner(f"Generating grounded answer with {selected_ollama_model}..."):
                            answer_text = generate_answer_with_ollama(
                                active_query,
                                results,
                                model=selected_ollama_model,
                                timeout=180.0,
                            )
                    except Exception as exc:
                        st.error(f"Could not generate local answer: {exc}")

                if answer_text is not None:
                    st.session_state["generated_answer_state"] = {
                        "key": ans_key,
                        "text": answer_text,
                        "label": used_label,
                        "model": used_model,
                    }
                    cached_ans = st.session_state["generated_answer_state"]

            if cached_ans is not None and cached_ans["key"] == ans_key:
                safe_ans = html.escape(cached_ans["text"])
                safe_source = html.escape(f"{cached_ans['model']} · {cached_ans['label']}")
                st.markdown(
                    f"""
                    <div class="answer-card">
                        <div class="answer-header">
                            <span>Grounded Answer</span>
                            <span>{safe_source}</span>
                        </div>
                        <p class="answer-body">{safe_ans}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### Cited Results")
        st.caption(
            "Showing top matching source chunks. "
            + (
                f"Click **Generate Answer ({active_gen_backend[0]}: {active_gen_backend[1]})** above for a direct answer grounded in these chunks."
                if active_gen_backend is not None
                else "Turn off **Include sample_docs/** in the sidebar to search only your uploaded files."
            )
        )
        for rank, hit in enumerate(results, start=1):
            render_citation_card(rank, hit, mode_key, active_query)
    else:
        st.markdown(
            """
            <div class="empty-state">
                <strong>Ready to search!</strong><br/>
                Enter a question or keyword above to inspect ranked chunks and citations.
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
