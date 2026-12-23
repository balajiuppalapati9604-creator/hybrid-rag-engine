# Hybrid RAG Document Engine (Zero API Keys by Default)

A lightweight, local **Hybrid Retrieval-Augmented Generation (RAG)** retrieval engine combining:
- **BM25 lexical search** (`rank-bm25`) for exact keywords/acronyms
- **Dense vector search** (`sentence-transformers` with `all-MiniLM-L6-v2`, ~80 MB RAM) for semantic meaning
- **Reciprocal Rank Fusion (RRF)** to merge both rankings cleanly
- **Exact chunk-level citations** (`filename#chunkN`) with sentence/word-boundary chunking

## Features
- **Zero external API keys by default** — runs 100% locally on CPU and stays fast on an 8 GB RAM laptop.
- **Drag-and-drop multi-file uploader** for `.pdf`, `.txt`, and `.md` files (with a toggle to include `sample_docs/` by default).
- **Interactive sidebar controls** — tune `top_k` (1–10), chunk size, chunk overlap, and search mode (`Hybrid (RRF)`, `BM25 only`, or `Vector only`).
- **Clean citation cards** displaying `filename#chunkN`, RRF score, BM25/Vector ranks (in Hybrid mode), and whole-word highlighted chunk text.
- **Sentence/word-boundary chunking** — avoids cutting words or sentences mid-stream across chunk boundaries while safely handling long unbroken tokens.
- **Cached embedding model** (`@st.cache_resource`) so `all-MiniLM-L6-v2` loads once and queries stay snappy.
- **Stop-word-aware BM25 & cleaner PDF handling** — strips punctuation/filler words for sharper rankings, sanitizes broken PDF characters, warns on garbled custom-font PDFs, and uses `PyMuPDF` automatically when installed (`pip install pymupdf`, otherwise falls back to `pypdf`).
- **Optional local grounded answers (Ollama)** — detects local Ollama models (e.g. `qwen3:4b`) to synthesize cited answers strictly from retrieved chunks with zero API keys. For faster CPU answers, smaller non-thinking models like `qwen2.5:1.5b` or `llama3.2:1b` are recommended.
- **Optional Cloud / API Mode (strictly opt-in)** — supports an in-memory API key for **Gemini API** or any **OpenAI-compatible endpoint** (OpenAI, Groq, OpenRouter, etc.) for grounded answers, plus an optional Gemini OCR fallback for scanned/garbled PDFs. Gracefully falls back to local retrieval/Ollama if no key is provided or a request fails.
- **CLI compatibility** — `rag_engine.py` continues to work standalone in the terminal.

## Quick Start

Install dependencies:
```bash
pip install -r requirements.txt
```

### Run Offline / Zero API Keys (Default)

Web UI:
```bash
streamlit run app.py
```

Terminal CLI:
```bash
python rag_engine.py
```

### Run with an Optional API Key (Streamlit UI)
API keys are **strictly optional** and are never required for indexing, search, or local Ollama answers:
1. Run `streamlit run app.py`.
2. In the sidebar under **Optional Cloud / API Mode**, switch **Provider** from `None (Local Only)` to `Gemini API` or `OpenAI-compatible API`.
3. Paste your API key into the password-masked input (stored **only** in `st.session_state` for your active browser session — never written to disk, `.env`, logs, or Git).
4. Check the explicit external-data opt-in checkbox before clicking **Generate Answer** (or toggling **Gemini OCR fallback** for scanned/garbled PDFs).

*(Optional)* For better local extraction of complex/regional-font PDFs without cloud APIs:
```bash
pip install pymupdf
```

## Privacy & Security
- In the default **None (Local Only)** mode, your documents and queries never leave your machine.
- In **Optional Cloud / API Mode**, only retrieved chunks (or PDF bytes if you explicitly enable Gemini OCR fallback) are sent to the provider you chose.
- **Never send sensitive personal IDs** (e.g., Aadhaar, passports, SSNs), financial statements, personal offer letters, or confidential company documents to third-party APIs.
- Do not commit personal PDFs, resumes, or `.env` files to a public repository. `.gitignore` excludes `.env`, `.env.*`, `.streamlit/secrets.toml`, `*.pdf`, and common local/sensitive filenames by default.

## Personal Twist Idea
Test the app by uploading your own non-sensitive PDFs, study notes, or project docs in the web UI (or dropping safe sample `.txt`/`.md` files into `sample_docs/`).

## Interview Talking Points
- Why Hybrid Search beats vector-only or keyword-only search
- How Reciprocal Rank Fusion (`1 / (k + rank)`) avoids score-scaling mismatches
- Why sentence/word-boundary chunking + overlap matters for retrieval recall and readable citations
- Privacy-by-default architecture: zero-key local retrieval with explicit opt-in cloud fallback
