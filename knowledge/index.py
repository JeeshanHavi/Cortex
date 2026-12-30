"""Document indexing and retrieval for the knowledge base.

Storage layout under ``DataBase/kb/``:

    docs.json    — registry of imported documents {id, name, path, added}
    index.pkl    — {vectorizer, matrix, chunks} pickle (rebuilt on change)

Only the index is persisted; original files are never modified or deleted.
"""

from __future__ import annotations

import json
import pickle
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import paths

KB_DIR = paths.DATA_DIR / "kb"
DOCS_PATH = KB_DIR / "docs.json"
INDEX_PATH = KB_DIR / "index.pkl"

SUPPORTED_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".py", ".js", ".ts", ".jsx", ".tsx",
    ".json", ".csv", ".log", ".html", ".htm", ".css", ".xml", ".yaml",
    ".yml", ".ini", ".cfg", ".toml", ".sql", ".sh", ".ps1", ".bat",
}
MAX_FILE_BYTES = 2_000_000
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
TOP_K = 5


def _load_docs() -> List[Dict[str, Any]]:
    try:
        data = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_docs(docs: List[Dict[str, Any]]) -> None:
    KB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DOCS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(docs, indent=2), encoding="utf-8")
    tmp.replace(DOCS_PATH)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunk(text: str) -> List[str]:
    """Paragraph-aware chunks of ~CHUNK_CHARS with overlap."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 > CHUNK_CHARS and buf:
            chunks.append(buf)
            buf = buf[-CHUNK_OVERLAP:] + "\n\n" + p
        else:
            buf = (buf + "\n\n" + p) if buf else p
        # hard-split very long paragraphs
        while len(buf) > CHUNK_CHARS * 2:
            chunks.append(buf[:CHUNK_CHARS])
            buf = buf[CHUNK_CHARS - CHUNK_OVERLAP:]
    if buf.strip():
        chunks.append(buf)
    return chunks or [text[:CHUNK_CHARS]]


def supported(path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTS


def import_file(file_path) -> Dict[str, Any]:
    """Import one document. Returns a status dict; raises on hard errors."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    if not supported(p):
        raise ValueError(f"Unsupported format '{p.suffix}' — supported: "
                         + ", ".join(sorted(SUPPORTED_EXTS)))
    if p.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("File too large (max 2 MB)")

    docs = _load_docs()
    for d in docs:
        if Path(d.get("path", "")).resolve() == p.resolve():
            return {"ok": True, "duplicate": True, "doc": d,
                    "message": "Already in knowledge base"}

    text = _read_text(p)
    if not text.strip():
        raise ValueError("File appears to be empty or binary")

    doc = {"id": uuid.uuid4().hex[:12], "name": p.name,
           "path": str(p.resolve()), "added": time.strftime("%Y-%m-%d %H:%M"),
           "chunks": len(_chunk(text))}
    docs.append(doc)
    _save_docs(docs)
    try:
        from knowledge import pipeline
        pipeline.mark_dirty()      # coalesced background rebuild
    except Exception:
        rebuild_index()
    return {"ok": True, "duplicate": False, "doc": doc,
            "message": f"Imported {doc['name']} ({doc['chunks']} chunks)"}


def remove_document(doc_id: str) -> bool:
    docs = _load_docs()
    kept = [d for d in docs if d.get("id") != doc_id]
    if len(kept) == len(docs):
        return False
    _save_docs(kept)
    try:
        from knowledge import pipeline
        pipeline.mark_dirty()
    except Exception:
        rebuild_index()
    return True


def list_documents() -> List[Dict[str, Any]]:
    return _load_docs()


def _build_chunks() -> List[Dict[str, Any]]:
    chunks = []
    for d in _load_docs():
        p = Path(d.get("path", ""))
        if not p.is_file():
            continue
        try:
            text = _read_text(p)
        except OSError:
            continue
        for i, c in enumerate(_chunk(text)):
            chunks.append({"doc_id": d["id"], "doc": d["name"],
                           "path": d["path"], "idx": i, "text": c})
    return chunks


def _tokens(text: str) -> List[str]:
    """Simple unigram+bigram tokens, English stopwords removed."""
    import re
    words = re.findall(r"[a-z0-9]+", text.lower())
    stops = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "are",
             "was", "for", "on", "with", "as", "at", "by", "it", "its",
             "that", "this", "be", "from", "not", "but", "have", "has"}
    words = [w for w in words if w not in stops and len(w) > 1]
    grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return grams


class _TfidfIndex:
    """Tiny TF-IDF index over tokenized chunks (numpy only — no sklearn
    dependency). Supports 1-2 gram features like TfidfVectorizer."""

    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf = None
        self.matrix = None          # scipy-free dense-ish csr via numpy
        self.chunks: List[Dict[str, Any]] = []

    def fit(self, texts: List[str], chunks: List[Dict[str, Any]]) -> None:
        import math
        import numpy as np

        self.chunks = chunks
        # document frequency per term
        df: Dict[str, int] = {}
        tokenized = [_tokens(t) for t in texts]
        for toks in tokenized:
            for term in set(toks):
                df[term] = df.get(term, 0) + 1
        # keep terms seen in >=1 doc and <=80% of docs (drop ultra-common)
        n = len(texts) or 1
        terms = sorted(t for t, c in df.items()
                       if 1 <= c <= max(2, int(0.8 * n)))
        self.vocab = {t: i for i, t in enumerate(terms)}
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1 for t in terms])
        # tf matrix (rows normalized)
        mat = np.zeros((len(texts), len(terms)), dtype=np.float32)
        for r, toks in enumerate(tokenized):
            for term in toks:
                j = self.vocab.get(term)
                if j is not None:
                    mat[r, j] += 1.0
            norm = np.linalg.norm(mat[r])
            if norm:
                mat[r] /= norm
        mat *= self.idf
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = mat / norms

    def query(self, text: str, k: int) -> List[Tuple[int, float]]:
        import numpy as np
        if self.matrix is None or not self.vocab:
            return []
        toks = _tokens(text)
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for term in set(toks):
            j = self.vocab.get(term)
            if j is not None:
                q[j] = 1.0
        q *= self.idf
        qn = np.linalg.norm(q)
        if qn == 0:
            return []
        q /= qn
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def rebuild_index() -> int:
    """Rebuild the TF-IDF index from all registered documents."""
    chunks = _build_chunks()
    KB_DIR.mkdir(parents=True, exist_ok=True)
    if not chunks:
        INDEX_PATH.write_bytes(pickle.dumps(
            {"index": None, "chunks": []}))
        _INDEX_CACHE.update(mtime=None, idx=None, chunks=[])
        return 0
    idx = _TfidfIndex()
    idx.fit([c["text"] for c in chunks], chunks)
    with open(INDEX_PATH, "wb") as f:
        pickle.dump({"index": idx, "chunks": chunks}, f)
    _INDEX_CACHE.update(mtime=None, idx=None, chunks=[])
    return len(chunks)


_INDEX_CACHE: Dict[str, Any] = {"mtime": None, "idx": None, "chunks": []}


def _load_index():
    """Load the pickled index, cached by file mtime.

    The TF-IDF matrix can be several MB — unpickling it per query was the
    dominant cost of every KB search. Rebuilds only when the file changes.
    """
    try:
        mtime = INDEX_PATH.stat().st_mtime
    except OSError:
        return None, []
    if _INDEX_CACHE["mtime"] == mtime and _INDEX_CACHE["idx"] is not None:
        return _INDEX_CACHE["idx"], _INDEX_CACHE["chunks"]
    try:
        with open(INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        idx, chunks = data.get("index"), data.get("chunks", [])
        _INDEX_CACHE.update(mtime=mtime, idx=idx, chunks=chunks)
        return idx, chunks
    except (OSError, pickle.PickleError, EOFError, AttributeError):
        return None, []


def search(query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
    """Return top-k chunks with scores. Empty list if index is empty.

    Results are cached per (index mtime, normalized query) — repeat
    questions skip the TF-IDF query entirely; any reindex invalidates.
    """
    from core import cachehierarchy as ch
    try:
        from knowledge import pipeline
        if pipeline.is_dirty():
            pipeline.flush_now()   # correctness before retrieval
    except Exception:
        pass
    layer = ch.layer("retrieval", max_entries=256, ttl=3600)
    try:
        isig = str(INDEX_PATH.stat().st_mtime_ns)
    except OSError:
        isig = "none"
    ck = ch.retrieval_key(isig, query)
    hit = layer.get(ck)
    if hit is not None:
        # re-apply freshness filter — a source file may have been
        # deleted since the candidates were cached (index mtime
        # doesn't change on source deletion)
        return _fresh_hits(hit, k)
    idx, chunks = _load_index()
    if idx is None or not chunks:
        layer.set(ck, [])
        return []
    cands = []
    for i, score in idx.query(query, k * 3):  # over-fetch; some may be stale
        c = dict(chunks[i])
        c["score"] = round(score, 4)
        cands.append(c)
    layer.set(ck, cands)          # cache candidates, not filtered results
    return _fresh_hits(cands, k)


def _fresh_hits(cands: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    """Drop chunks whose source file was deleted/moved; cap at k."""
    out = []
    for c in cands:
        try:
            if not Path(c.get("path", "")).is_file():
                continue
        except OSError:
            continue
        out.append(c)
        if len(out) >= k:
            break
    return out


def ask(query: str) -> Dict[str, Any]:
    """Retrieve context and ask the configured LLM. Returns answer + sources."""
    hits = search(query)
    if not hits:
        return {"answer": None, "sources": [],
                "message": "Knowledge base is empty or nothing matched."}
    context = "\n\n".join(
        f"[Source: {h['doc']} — excerpt {h['idx'] + 1}]\n{h['text']}"
        for h in hits)
    prompt = (
        "Answer the question using ONLY the excerpts below. If they don't "
        "contain the answer, say so. Cite sources as [doc name].\n\n"
        f"Excerpts:\n{context}\n\nQuestion: {query}\n\nAnswer:")
    from brain import llm
    answer = llm.invoke(prompt)
    return {"answer": answer, "sources": hits}
