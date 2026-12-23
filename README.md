# Hybrid RAG Document Engine (Zero API Keys)

A lightweight, local **Hybrid Retrieval-Augmented Generation (RAG)** retrieval engine combining:
- **BM25 lexical search** (`rank-bm25`) for exact keywords/acronyms
- **Dense vector search** (`sentence-transformers` with `all-MiniLM-L6-v2`, ~80 MB RAM) for semantic meaning
- **Reciprocal Rank Fusion (RRF)** to merge both rankings cleanly
- **Exact chunk-level citations** (`filename#chunkN`)

## Quick Start
```bash
pip install -r requirements.txt
python rag_engine.py
```

## Personal Twist Idea
Drop your own PDFs, class notes, or resume into `sample_docs/` and ask questions against them.

## Interview Talking Points
- Why Hybrid Search beats vector-only or keyword-only search
- How Reciprocal Rank Fusion (`1 / (k + rank)`) avoids score-scaling mismatches
- Why chunk size + overlap matters for retrieval recall
