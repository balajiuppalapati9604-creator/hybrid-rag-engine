"""
Hybrid RAG Document Engine (Zero API Keys)
Combines BM25 (keyword) + Sentence-Transformers (semantic vector) via Reciprocal Rank Fusion (RRF).
Runs locally on CPU with low RAM usage (~80 MB embedding model).
"""
import base64
import io
import json
import os
import glob
import re
import urllib.error
import urllib.request
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
from rank_bm25 import BM25Okapi
from pypdf import PdfReader

try:
    import fitz  # Optional PyMuPDF for cleaner complex/regional PDF extraction
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "whom", "whose", "why", "will", "with",
}

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_COMPAT_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.openai.com/v1"
MAX_CLOUD_PDF_BYTES = 15 * 1024 * 1024

GROUNDED_SYSTEM_PROMPT = (
    "Answer strictly from the provided chunks. Cite chunk IDs like [filename#chunk1]. "
    "Distinguish the primary subject's name from related/guardian/care-of names "
    "(e.g., C/O, S/O, W/O, D/O). If the answer is not clearly present in the chunks, "
    "say so plainly and do not guess."
)


def _redact_secret(message: str, secret: str) -> str:
    """Ensure an API key is never leaked in error text."""
    if secret:
        return message.replace(secret, "[REDACTED]")
    return message


def _format_rag_context(hits: List[Dict]) -> str:
    return "\n\n".join(f"[{h['id']}]\n{h['text']}" for h in hits)


def clean_extracted_text(text: str) -> str:
    """Remove null bytes, replacement glyphs, and non-printable control chars."""
    text = text.replace("\x00", " ").replace("\ufffd", " ")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Remove Private Use Area glyphs often produced by broken PDF font CMaps
    text = re.sub(r"[\ue000-\uf8ff]", " ", text)
    return text


def extract_pdf_text(source: Union[str, bytes, io.BytesIO]) -> str:
    """Extract PDF text using PyMuPDF if available, otherwise pypdf."""
    if HAS_FITZ:
        if isinstance(source, str):
            doc = fitz.open(source)
        elif isinstance(source, bytes):
            doc = fitz.open(stream=source, filetype="pdf")
        else:
            doc = fitz.open(stream=source.getvalue(), filetype="pdf")
        try:
            text = "\n".join(page.get_text("text") or "" for page in doc)
        finally:
            doc.close()
        return clean_extracted_text(text)

    if isinstance(source, bytes):
        reader = PdfReader(io.BytesIO(source))
    else:
        reader = PdfReader(source)
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    return clean_extracted_text(text)


def detect_garbled_text(text: str) -> bool:
    """Heuristic check for PDFs with broken font encodings or heavy OCR noise."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if len(non_ws) < 40:
        return False
    # Count characters that are neither normal letters/digits/basic punctuation
    weird = sum(
        1
        for ch in non_ws
        if ch in "\ufffd□■◆◇" or (0xE000 <= ord(ch) <= 0xF8FF)
    )
    # Also flag mixed isolated Latin + Indic fragments caused by broken CMaps
    indic_count = sum(1 for ch in non_ws if 0x0900 <= ord(ch) <= 0x0D7F)
    latin_count = sum(1 for ch in non_ws if ("a" <= ch.lower() <= "z"))
    broken_pairs = len(re.findall(r"[A-Z]{2}[\u0900-\u0D7F]|[a-zA-Z][\u0900-\u0D7F][a-zA-Z]", text))
    return weird >= 3 or (indic_count > 5 and latin_count > 5 and broken_pairs >= 2)


def tokenize(text: str) -> List[str]:
    """Unicode-safe tokenizer that strips punctuation and common English stop words."""
    raw = [t.strip(".,!?;:\"'()[]{}<>-—–/\\|_`~@#$%^&*+=•") for t in text.lower().split()]
    tokens = [t for t in raw if t]
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered or tokens


def get_ollama_models(timeout: float = 1.5) -> List[str]:
    """Return locally available Ollama model names, or [] if Ollama is unreachable."""
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in data.get("models", []) if "name" in m]
    except Exception:
        return []


def generate_answer_with_ollama(
    query: str,
    hits: List[Dict],
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: float = 180.0,
) -> str:
    """Generate a grounded answer from retrieved chunks using a local Ollama model."""
    if not hits:
        return "No relevant context chunks were retrieved."

    context_text = _format_rag_context(hits)
    system_prompt = GROUNDED_SYSTEM_PROMPT
    user_prompt = (
        f"Chunks:\n{context_text}\n\n"
        f"Question: {query}\n"
        "Give a brief, direct answer:"
    )

    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": 0.1,
            "num_predict": 1024,
        },
    }

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc

    content = (data.get("message", {}) or {}).get("content", "").strip()
    # Defensive strip if a model emits <think>...</think> inline inside content
    if "</think>" in content:
        content = content.split("</think>")[-1].strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content or "The local model returned an empty answer."


def generate_answer_with_gemini(
    query: str,
    hits: List[Dict],
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: float = 60.0,
) -> str:
    """Generate a grounded answer via the Gemini REST API using an in-memory API key."""
    if not api_key or not api_key.strip():
        raise ValueError("Gemini API key is required.")
    if not hits:
        return "No relevant context chunks were retrieved."

    key = api_key.strip()
    model_id = (model or DEFAULT_GEMINI_MODEL).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    user_prompt = (
        f"Chunks:\n{_format_rag_context(hits)}\n\n"
        f"Question: {query}\n"
        "Give a brief, direct answer citing chunk IDs like [filename#chunk1]:"
    )
    payload = {
        "system_instruction": {"parts": [{"text": GROUNDED_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = _redact_secret(exc.read().decode("utf-8", errors="ignore"), key)
        raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail[:300]}") from exc
    except Exception as exc:
        raise RuntimeError(_redact_secret(str(exc), key)) from exc

    candidates = data.get("candidates") or []
    if not candidates:
        return "Gemini returned no answer candidates."
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
    return text or "Gemini returned an empty answer."


def generate_answer_with_openai_compat(
    query: str,
    hits: List[Dict],
    api_key: str,
    base_url: str = DEFAULT_OPENAI_COMPAT_BASE_URL,
    model: str = DEFAULT_OPENAI_COMPAT_MODEL,
    timeout: float = 60.0,
) -> str:
    """Generate a grounded answer via an OpenAI-compatible Chat Completions endpoint."""
    if not api_key or not api_key.strip():
        raise ValueError("API key is required.")
    if not hits:
        return "No relevant context chunks were retrieved."

    key = api_key.strip()
    endpoint = (base_url or DEFAULT_OPENAI_COMPAT_BASE_URL).strip().rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"
    model_id = (model or DEFAULT_OPENAI_COMPAT_MODEL).strip()

    user_prompt = (
        f"Chunks:\n{_format_rag_context(hits)}\n\n"
        f"Question: {query}\n"
        "Give a brief, direct answer citing chunk IDs like [filename#chunk1]:"
    )
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = _redact_secret(exc.read().decode("utf-8", errors="ignore"), key)
        raise RuntimeError(f"API HTTP {exc.code}: {detail[:300]}") from exc
    except Exception as exc:
        raise RuntimeError(_redact_secret(str(exc), key)) from exc

    choices = data.get("choices") or []
    if not choices:
        return "The API returned no answer choices."
    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    return content or "The API returned an empty answer."


def extract_pdf_with_gemini(
    pdf_bytes: bytes,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: float = 90.0,
) -> str:
    """Optional OCR/vision text extraction for scanned or garbled PDFs via Gemini API."""
    if not api_key or not api_key.strip():
        raise ValueError("Gemini API key is required for OCR fallback.")
    if len(pdf_bytes) > MAX_CLOUD_PDF_BYTES:
        raise ValueError(
            f"PDF exceeds {MAX_CLOUD_PDF_BYTES // (1024 * 1024)} MB limit for inline Gemini OCR."
        )

    key = api_key.strip()
    model_id = (model or DEFAULT_GEMINI_MODEL).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    encoded = base64.b64encode(pdf_bytes).decode("ascii")
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Extract and transcribe all readable text from this PDF faithfully, "
                            "preserving field labels and reading order. Do not invent missing text."
                        )
                    },
                    {
                        "inline_data": {
                            "mime_type": "application/pdf",
                            "data": encoded,
                        }
                    },
                ],
            }
        ],
        "generationConfig": {"temperature": 0.0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = _redact_secret(exc.read().decode("utf-8", errors="ignore"), key)
        raise RuntimeError(f"Gemini OCR HTTP {exc.code}: {detail[:300]}") from exc
    except Exception as exc:
        raise RuntimeError(_redact_secret(str(exc), key)) from exc

    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    text = "\n".join(p.get("text", "") for p in parts if p.get("text"))
    return clean_extracted_text(text)


def load_documents(folder: str) -> List[Dict]:
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        ext = os.path.splitext(path)[1].lower()
        name = os.path.basename(path)
        if ext == ".txt" or ext == ".md":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                docs.append({"source": name, "text": clean_extracted_text(f.read())})
        elif ext == ".pdf":
            docs.append({"source": name, "text": extract_pdf_text(path)})
    return docs


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks, preferring sentence then word boundaries."""
    text = " ".join(text.split())
    if not text:
        return []

    chunk_size = max(1, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))
    text_len = len(text)
    if text_len <= chunk_size:
        return [text]

    sentence_end_re = re.compile(r"[.!?;\u0964]\s")
    chunks: List[str] = []
    start = 0

    while start < text_len:
        raw_end = min(start + chunk_size, text_len)

        if raw_end == text_len:
            end = text_len
        else:
            # 1. Prefer ending at a sentence boundary in the back half of the chunk window
            min_sentence_end = start + max(1, int(chunk_size * 0.45))
            end = -1
            for match in sentence_end_re.finditer(text, min_sentence_end, raw_end + 1):
                end = match.start() + 1  # Include sentence-ending punctuation

            # 2. Otherwise end at the last complete word boundary (space)
            if end == -1:
                space_idx = text.rfind(" ", start + 1, raw_end + 1)
                if space_idx != -1:
                    end = space_idx
                else:
                    # 3. Fallback for a single unbroken token longer than chunk_size
                    end = raw_end

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Advance past whitespace when overlap is zero
        if overlap == 0:
            next_start = end
            while next_start < text_len and text[next_start] == " ":
                next_start += 1
            start = max(start + 1, next_start)
            continue

        # Choose an overlap start aligned to a clean sentence or word boundary
        chunk_span = end - start
        effective_overlap = min(overlap, max(1, chunk_span // 2))
        target_start = max(start + 1, end - effective_overlap)

        # 1. Prefer starting the overlap at a sentence boundary near target_start
        next_start = -1
        max_sentence_lookback = min(int(chunk_size * 0.55), max(overlap, int(overlap * 2.2)))
        lookback_limit = max(start + 1, end - max_sentence_lookback)
        sentence_starts = [
            match.end()
            for match in sentence_end_re.finditer(text, lookback_limit, end)
            if start < match.end() < end
        ]
        if sentence_starts:
            next_start = min(sentence_starts, key=lambda pos: abs(pos - target_start))

        # 2. Otherwise align to a word boundary near target_start (preferring forward if close)
        if next_start == -1:
            space_after = text.find(" ", target_start, end)
            space_before = text.rfind(" ", start, target_start)
            if space_after != -1:
                next_start = space_after + 1
            elif space_before != -1 and space_before + 1 > start:
                next_start = space_before + 1
            else:
                # 3. Fallback inside a single unbroken token longer than chunk_size
                next_start = target_start

        while next_start < text_len and text[next_start] == " ":
            next_start += 1

        start = max(start + 1, next_start)

    return chunks


class HybridRAGEngine:
    def __init__(
        self,
        docs_folder: Optional[str] = None,
        model_name: str = "all-MiniLM-L6-v2",
        use_embeddings: bool = True,
        documents: Optional[List[Dict]] = None,
        chunk_size: int = 250,
        overlap: int = 50,
        embedding_model=None,
    ):
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: List[Dict] = []

        if documents is not None:
            raw_docs = documents
        elif docs_folder is not None:
            raw_docs = load_documents(docs_folder)
        else:
            raise ValueError("Provide either docs_folder or documents.")

        for doc in raw_docs:
            for idx, c in enumerate(chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)):
                self.chunks.append({
                    "id": f"{doc['source']}#chunk{idx + 1}",
                    "source": doc["source"],
                    "text": c,
                })

        if not self.chunks:
            source_desc = docs_folder if docs_folder is not None else "provided documents"
            raise ValueError(f"No readable .txt, .md, or .pdf text found in {source_desc}")

        # 1. BM25 Lexical Index (stop-word aware, punctuation-stripped)
        tokenized = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

        # 2. Dense Vector Index (Optional fallback to BM25-only if not installed)
        self.use_embeddings = use_embeddings and (embedding_model is not None or HAS_ST)
        self.model = None
        self.embeddings = None
        if self.use_embeddings:
            if embedding_model is not None:
                self.model = embedding_model
            else:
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

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> List[Dict]:
        mode = mode.lower().strip()
        if mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError(f"Unsupported search mode: {mode!r}. Use 'hybrid', 'bm25', or 'vector'.")

        has_vectors = (
            self.use_embeddings
            and self.model is not None
            and self.embeddings is not None
        )
        if mode == "vector" and not has_vectors:
            raise RuntimeError("Vector search requires sentence-transformers embeddings to be loaded.")

        top_k = max(1, min(int(top_k), len(self.chunks)))

        # BM25 ranking (stop-word aware, punctuation-stripped)
        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_rank = np.argsort(bm25_scores, kind="stable")[::-1].tolist()
        bm25_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(bm25_rank, start=1)}

        # Vector ranking (when needed and available)
        cos_scores = None
        vec_rank_map: Dict[int, int] = {}
        vec_rank: List[int] = []
        if has_vectors and mode in {"hybrid", "vector"}:
            q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            cos_scores = self.embeddings @ q_emb
            vec_rank = np.argsort(cos_scores, kind="stable")[::-1].tolist()
            vec_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(vec_rank, start=1)}

        if mode == "bm25":
            rankings = [bm25_rank]
        elif mode == "vector":
            rankings = [vec_rank]
        else:
            rankings = [bm25_rank, vec_rank] if has_vectors else [bm25_rank]

        fused = self._rrf_fuse(rankings)[:top_k]
        results = []
        for doc_idx, score in fused:
            item = dict(self.chunks[doc_idx])
            item["rrf_score"] = round(score, 4)
            item["bm25_rank"] = bm25_rank_map[doc_idx] if mode in {"hybrid", "bm25"} else None
            item["bm25_score"] = round(float(bm25_scores[doc_idx]), 4) if mode in {"hybrid", "bm25"} else None
            item["vector_rank"] = vec_rank_map.get(doc_idx) if (has_vectors and mode in {"hybrid", "vector"}) else None
            item["vector_score"] = (
                round(float(cos_scores[doc_idx]), 4)
                if (cos_scores is not None and mode in {"hybrid", "vector"})
                else None
            )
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
