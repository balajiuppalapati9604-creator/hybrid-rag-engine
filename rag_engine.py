"""
Hybrid RAG Document Engine (Zero API Keys)
Combines BM25 (keyword) + Sentence-Transformers (semantic vector) via Reciprocal Rank Fusion (RRF).
Runs locally on CPU with low RAM usage (~80 MB embedding model).
"""
import os
import glob
from typing import List, Dict, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from pypdf import PdfReader

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False


def load_documents(folder: str) -> List[Dict]:
    docs = []
    for path in glob.glob(os.path.join(folder, "*")):
        ext = os.path.splitext(path)[1].lower()
        name = os.path.basename(path)
        if ext == ".txt" or ext == ".md":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                docs.append({"source": name, "text": f.read()})
        elif ext == ".pdf":
            reader = PdfReader(path)
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
            docs.append({"source": name, "text": text})
    return docs


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> List[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += chunk_size - overlap
    return chunks


class HybridRAGEngine:
    def __init__(self, docs_folder: str, model_name: str = "all-MiniLM-L6-v2", use_embeddings: bool = True):
        self.chunks: List[Dict] = []
        raw_docs = load_documents(docs_folder)
        for doc in raw_docs:
            for idx, c in enumerate(chunk_text(doc["text"])):
                self.chunks.append({
                    "id": f"{doc['source']}#chunk{idx + 1}",
                    "source": doc["source"],
                    "text": c,
                })

        if not self.chunks:
            raise ValueError(f"No readable .txt, .md, or .pdf files found in {docs_folder}")

        # 1. BM25 Lexical Index
        tokenized = [c["text"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

        # 2. Dense Vector Index (Optional fallback to BM25-only if not installed)
        self.use_embeddings = use_embeddings and HAS_ST
        self.model = None
        self.embeddings = None
        if self.use_embeddings:
            print(f"Loading lightweight embedding model: {model_name} ...")
            self.model = SentenceTransformer(model_name)
            self.embeddings = self.model.encode(
                [c["text"] for c in self.chunks],
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def _rrf_fuse(self, rankings: List[List[int]], k: int = 60) -> List[Tuple[int, float]]:
        scores: Dict[int, float] = {}
        for rank_list in rankings:
            for rank, doc_idx in enumerate(rank_list, start=1):
                scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        # BM25 ranking
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_rank = np.argsort(bm25_scores)[::-1].tolist()

        rankings = [bm25_rank]
        # Vector ranking
        if self.use_embeddings and self.model is not None and self.embeddings is not None:
            q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            cos_scores = self.embeddings @ q_emb
            vec_rank = np.argsort(cos_scores)[::-1].tolist()
            rankings.append(vec_rank)

        fused = self._rrf_fuse(rankings)[:top_k]
        results = []
        for doc_idx, score in fused:
            item = dict(self.chunks[doc_idx])
            item["rrf_score"] = round(score, 4)
            results.append(item)
        return results


def main():
    docs_folder = os.path.join(os.path.dirname(__file__), "sample_docs")
    engine = HybridRAGEngine(docs_folder)
    mode = "Hybrid (BM25 + Dense Vector + RRF)" if engine.use_embeddings else "BM25-only"
    print(f"\nIndexed {len(engine.chunks)} chunks | Mode: {mode}")
    print("Type a question (or 'exit' to quit):")

    while True:
        q = input("\n> ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        hits = engine.search(q, top_k=3)
        print("\nTop cited results:")
        for i, h in enumerate(hits, start=1):
            print(f"  {i}. [{h['id']}] (RRF: {h['rrf_score']}) -> {h['text']}")


if __name__ == "__main__":
    main()
