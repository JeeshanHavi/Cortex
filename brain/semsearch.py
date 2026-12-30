"""Semantic search & embedding evaluation.

Components kept SEPARATE so contributions are measurable:
  lexical  — term-overlap retrieval (exact-match friendly)
  semantic — dense-vector cosine similarity
  hybrid   — weighted combination
  rerank   — optional cross-encoder-style callable

Embedder is pluggable. Default ``HashEmbedder`` is deterministic
feature-hashing (unigram+bigram → fixed-dim L2-normalized vectors) —
real cosine similarity, zero deps, versioned. A real model embedder
(e.g. sentence-transformers) drops in via the same interface; nothing
here claims quality it can't measure — ``evaluate()`` produces the
numbers.

Honesty rules:
- Semantic similarity is NOT factual equivalence — results carry
  source ids + scores + the strategy that produced them; consumers
  must attribute, not assume.
- Vectors are bound to (model_id, version, preprocessing_version) —
  changing any invalidates old vectors; ``check_compat()`` flags them.
- ACL boundaries enforced at query time: results outside the caller's
  owner/workspace are filtered BEFORE ranking, never after.
"""
import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

_DIM = 256
_TOKEN = re.compile(r"\w+")


class SearchError(Exception):
    pass


# ---------------------------------------------------------------------------
# Embedders — pluggable, versioned
# ---------------------------------------------------------------------------

class HashEmbedder:
    """Deterministic feature-hashing embedder — the honest baseline.

    Not a trained model: hashed n-gram vectors give real (if shallow)
    semantic-ish similarity. Versioned so upgrades invalidate vectors.
    """
    model_id = "hash-embedder"
    version = "1.0"
    preprocessing_version = "lowercase-unigram-bigram"
    dim = _DIM

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> List[float]:
        toks = _TOKEN.findall(text.lower())
        feats = toks + [toks[i] + "_" + toks[i + 1]
                        for i in range(len(toks) - 1)]
        vec = [0.0] * _DIM
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16)
            vec[h % _DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def compat_key(self) -> str:
        return f"{self.model_id}:{self.version}:{self.preprocessing_version}"


def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))   # vectors are L2-normalized


# ---------------------------------------------------------------------------
# Document store with ACL boundaries + vector versioning
# ---------------------------------------------------------------------------

@dataclass
class Doc:
    id: str
    text: str
    owner: str = "default"
    workspace: str = "default"
    tags: List[str] = field(default_factory=list)
    vector: Optional[List[float]] = None
    vector_key: str = ""


class VectorStore:
    def __init__(self, embedder: Optional[HashEmbedder] = None):
        self.embedder = embedder or HashEmbedder()
        self.docs: Dict[str, Doc] = {}

    def add(self, doc_id: str, text: str, owner: str = "default",
            workspace: str = "default",
            tags: Optional[List[str]] = None) -> Doc:
        vec = self.embedder.embed([text])[0]
        d = Doc(id=doc_id, text=text, owner=owner, workspace=workspace,
                tags=tags or [], vector=vec,
                vector_key=self.embedder.compat_key())
        self.docs[doc_id] = d
        return d

    def _acl_ok(self, d: Doc, owner: str, workspace: str) -> bool:
        """Boundary check — a doc is visible only to its owner within
        its workspace (or explicitly shared workspace='*')."""
        if d.workspace == "*":
            return d.owner in (owner, "*")
        return d.owner == owner and d.workspace == workspace

    def check_compat(self) -> Dict[str, Any]:
        """Flag vectors built with a different embedder/preprocessing."""
        current = self.embedder.compat_key()
        stale = [d.id for d in self.docs.values()
                 if d.vector_key and d.vector_key != current]
        return {"current_key": current, "n_stale": len(stale),
                "stale_ids": stale[:20],
                "note": "stale vectors must be re-embedded before "
                        "semantic search — lexical still works"}

    def reembed(self, doc_ids: Optional[List[str]] = None) -> int:
        """Re-embed stale (or all) docs with the current embedder."""
        ids = doc_ids or list(self.docs)
        n = 0
        for did in ids:
            d = self.docs.get(did)
            if d is None:
                continue
            d.vector = self.embedder.embed([d.text])[0]
            d.vector_key = self.embedder.compat_key()
            n += 1
        return n

    # -- retrieval strategies (separate, composable) -------------------------

    def lexical_scores(self, query: str,
                       allowed: List[Doc]) -> Dict[str, float]:
        """TF-IDF-lite cosine on term counts — exact-match friendly."""
        qt = Counter(_TOKEN.findall(query.lower()))
        scores = {}
        for d in allowed:
            dt = Counter(_TOKEN.findall(d.text.lower()))
            dot = sum(qt[t] * dt[t] for t in qt.keys() & dt.keys())
            qn = math.sqrt(sum(v * v for v in qt.values())) or 1
            dn = math.sqrt(sum(v * v for v in dt.values())) or 1
            scores[d.id] = dot / (qn * dn) if dot else 0.0
        return scores

    def semantic_scores(self, query_vec: List[float],
                        allowed: List[Doc]) -> Dict[str, float]:
        return {d.id: (_cosine(query_vec, d.vector)
                       if d.vector and d.vector_key ==
                       self.embedder.compat_key() else 0.0)
                for d in allowed}

    def search(self, query: str, k: int = 5,
               owner: str = "default", workspace: str = "default",
               strategy: str = "hybrid", alpha: float = 0.5,
               rerank_fn: Optional[Callable[[str, Doc], float]] = None,
               tag_filter: Optional[List[str]] = None) -> List[Dict]:
        """Retrieve top-k with provenance. ACL filter BEFORE ranking."""
        allowed = [d for d in self.docs.values()
                   if self._acl_ok(d, owner, workspace)
                   and (not tag_filter or
                        any(t in d.tags for t in tag_filter))]
        if not allowed:
            return []
        lex = self.lexical_scores(query, allowed)
        qv = self.embedder.embed([query])[0]
        sem = self.semantic_scores(qv, allowed)

        if strategy == "lexical":
            scores = lex
        elif strategy == "semantic":
            scores = sem
        elif strategy == "hybrid":
            scores = {d.id: alpha * lex[d.id] + (1 - alpha) * sem[d.id]
                      for d in allowed}
        else:
            raise SearchError(f"unknown strategy {strategy}")

        ranked = sorted(allowed, key=lambda d: -scores[d.id])[:k]
        results = [{"id": d.id, "score": round(scores[d.id], 4),
                    "strategy": strategy, "owner": d.owner,
                    "workspace": d.workspace, "tags": d.tags,
                    "snippet": d.text[:120],
                    "note": "similarity ≠ factual equivalence — "
                            "attribute to source"}
                   for d in ranked if scores[d.id] > 0]
        if rerank_fn is not None:
            for r in results:
                r["rerank_score"] = round(rerank_fn(query,
                                        self.docs[r["id"]]), 4)
            results.sort(key=lambda r: -(r.get("rerank_score") or 0))
        return results


# ---------------------------------------------------------------------------
# Evaluation — versioned dataset → recall/precision/MRR/nDCG + latency
# ---------------------------------------------------------------------------

def evaluate(store: VectorStore,
             dataset: List[Dict[str, Any]],
             strategy: str = "hybrid", k: int = 5,
             alpha: float = 0.5) -> Dict[str, Any]:
    """Score a retrieval strategy on labeled queries.

    dataset: [{"query": str, "relevant": [doc_ids], "grades"?: {id:rel}}]
    Metrics: recall@k, precision@k, MRR, nDCG@k (graded if provided),
    mean latency ms.
    """
    recalls, precs, mrrs, ndcgs, lats = [], [], [], [], []
    for item in dataset:
        rel = set(item["relevant"])
        grades = item.get("grades", {i: 1 for i in rel})
        t0 = time.perf_counter()
        res = store.search(item["query"], k=k, strategy=strategy,
                           alpha=alpha)
        lats.append((time.perf_counter() - t0) * 1000)
        got = [r["id"] for r in res]
        hits = rel & set(got)
        recalls.append(len(hits) / max(len(rel), 1))
        precs.append(len(hits) / max(len(got), 1))
        # MRR — first relevant rank
        for i, gid in enumerate(got):
            if gid in rel:
                mrrs.append(1.0 / (i + 1))
                break
        else:
            mrrs.append(0.0)
        # nDCG@k with graded relevance (default gain=1)
        dcg = sum(grades.get(gid, 0) / math.log2(i + 2)
                  for i, gid in enumerate(got))
        ideal = sorted((grades.get(i, 0) for i in rel), reverse=True)
        idcg = sum(g / math.log2(i + 2)
                   for i, g in enumerate(ideal[:k]))
        ndcgs.append(dcg / idcg if idcg else 0.0)
    n = max(len(dataset), 1)
    return {
        "strategy": strategy, "k": k, "alpha": alpha,
        "n_queries": len(dataset),
        "recall_at_k": round(sum(recalls) / n, 4),
        "precision_at_k": round(sum(precs) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "ndcg_at_k": round(sum(ndcgs) / n, 4),
        "latency_ms_mean": round(sum(lats) / n, 3),
        "latency_ms_p95": round(sorted(lats)[int(n * 0.95)], 3)
        if lats else 0,
    }
