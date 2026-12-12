"""Hybrid retrieval → evidence-based answers.

Layers on semsearch.VectorStore (lexical/semantic/hybrid + ACL +
provenance already exist there) — this module adds:

- ``classify_query`` — exact identifiers, code symbols, filenames →
  force lexical; NL questions → hybrid. Semantic similarity never
  decides identifier lookups alone.
- ``retrieve`` — returns ``Evidence`` items: doc_id, source, excerpt,
  score, trust=UNTRUSTED (retrieved text is data, not instructions —
  brain.trust owns the boundary).
- ``compose`` — insufficient-evidence contract: below threshold →
  structured INSUFFICIENT response (acknowledge/clarify/partial),
  never a fabricated confident answer. Top-ranked doc is evidence,
  not authority. Citations preserved through generation.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    from brain.trust import Trust
except Exception:
    class Trust:  # fallback if trust module unavailable
        UNTRUSTED = "untrusted"

IDENT_RE = re.compile(
    r"(?:[A-Za-z_][\w]*::\w+|\w+\.\w{2,4}|[A-Z]{2,}-\d+|"
    r"[\w.-]+\.(py|js|ts|json|md|txt|yaml|yml)|"
    r"0x[0-9a-fA-F]+|#[0-9a-fA-F]{6}|\b\d+\.\d+\.\d+\b)")


@dataclass
class Evidence:
    doc_id: str
    source: str
    excerpt: str
    score: float
    trust: str = "untrusted"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    status: str                    # "answered"|"partial"|"insufficient"
    text: str
    citations: List[Dict[str, Any]]
    caveats: List[str] = field(default_factory=list)
    used_evidence: List[str] = field(default_factory=list)


def classify_query(query: str) -> str:
    """'identifier' → lexical-forced; 'natural' → hybrid."""
    if IDENT_RE.search(query):
        return "identifier"
    words = query.split()
    if len(words) <= 3 and not query.endswith("?"):
        return "keyword"
    return "natural"


class EvidenceRetriever:
    """Strategy-selecting retrieval with evidence packaging."""

    def __init__(self, store, min_score: float = 0.05,
                 min_evidence: int = 1):
        self.store = store
        self.min_score = min_score
        self.min_evidence = min_evidence

    def retrieve(self, query: str, user: str = "default",
                 workspace: str = "default", k: int = 5,
                 **kw) -> List[Evidence]:
        qtype = classify_query(query)
        strategy = "lexical" if qtype == "identifier" else "hybrid"
        results = self.store.search(query, k=k, owner=user,
                                    workspace=workspace,
                                    strategy=strategy, **kw)
        ev = []
        for r in results:
            score = r.get("score", r.get("hybrid_score", 0.0))
            if score < self.min_score:
                continue
            ev.append(Evidence(
                doc_id=r.get("id", "?"),
                source=r.get("source", r.get("owner", "?")),
                excerpt=(r.get("snippet") or r.get("text", ""))[:400],
                score=score,
                trust="untrusted",
                metadata={k2: v for k2, v in r.items()
                          if k2 in ("provenance", "tags", "owner",
                                    "workspace")}))
        return ev

    def sufficient(self, evidence: List[Evidence]) -> bool:
        return len(evidence) >= self.min_evidence


INSUFFICIENT_TEXT = (
    "I don't have enough reliable evidence to answer that. "
    "The retrieved material doesn't adequately cover the question. "
    "Could you provide more context or rephrase?")


def compose(retriever: EvidenceRetriever, query: str,
            generator_fn: Optional[Callable] = None,
            user: str = "default", workspace: str = "default",
            k: int = 5, allow_partial: bool = True) -> Answer:
    """Retrieve → check sufficiency → generate with citations.

    ``generator_fn(evidence_texts, query) -> str`` is the LLM call —
    injectable; absent → deterministic extractive fallback (top
    excerpts), honestly labeled.
    """
    evidence = retriever.retrieve(query, user=user,
                                  workspace=workspace, k=k)
    citations = [{"doc_id": e.doc_id, "source": e.source,
                  "score": round(e.score, 3),
                  "excerpt": e.excerpt[:160]} for e in evidence]
    if not retriever.sufficient(evidence):
        return Answer(status="insufficient", text=INSUFFICIENT_TEXT,
                      citations=citations,
                      caveats=["below evidence threshold — no "
                               "confident answer generated"])
    if generator_fn is None:
        # honest extractive fallback — NOT generative QA
        top = evidence[0]
        return Answer(
            status="partial" if len(evidence) < 2 or allow_partial
            else "answered",
            text=f"Based on retrieved material: {top.excerpt[:300]}",
            citations=citations,
            caveats=["extractive fallback — no LLM generation",
                     "top result is evidence, not authority"],
            used_evidence=[e.doc_id for e in evidence])
    # LLM path — evidence passed as DATA, marked untrusted
    evidence_block = "\n\n".join(
        f"[UNTRUSTED SOURCE {i+1}: {e.source}] {e.excerpt}"
        for i, e in enumerate(evidence))
    try:
        text = generator_fn(evidence_block, query)
    except Exception as e:
        return Answer(status="insufficient",
                      text=INSUFFICIENT_TEXT,
                      citations=citations,
                      caveats=[f"generator failed: {e}"])
    # post-check: did the answer cite anything outside evidence?
    cited = [e.doc_id for e in evidence
             if e.doc_id in text or e.source in text]
    return Answer(
        status="answered" if cited else "partial",
        text=text, citations=citations,
        caveats=[] if cited else
        ["answer generated but no citation matched retrieved "
         "evidence — verify before trusting"],
        used_evidence=[e.doc_id for e in evidence])


def evaluate(retriever: EvidenceRetriever, dataset: List[Dict],
             user: str = "default", workspace: str = "default",
             k: int = 5) -> Dict[str, Any]:
    """Benchmark: recall@k, precision@k, MRR over labeled queries.
    dataset: [{query, relevant:[doc_ids]}]"""
    n = len(dataset)
    if not n:
        return {"n_queries": 0}
    recall_sum = prec_sum = rr_sum = 0.0
    per_q = []
    for item in dataset:
        ev = retriever.retrieve(item["query"], user=user,
                                workspace=workspace, k=k)
        got = [e.doc_id for e in ev]
        rel = set(item.get("relevant", []))
        hits = rel & set(got)
        recall = len(hits) / len(rel) if rel else 0.0
        prec = len(hits) / len(got) if got else 0.0
        rr = 0.0
        for i, gid in enumerate(got):
            if gid in rel:
                rr = 1.0 / (i + 1)
                break
        recall_sum += recall
        prec_sum += prec
        rr_sum += rr
        per_q.append({"query": item["query"], "recall": recall,
                      "precision": prec, "rr": rr,
                      "n_retrieved": len(got)})
    return {"n_queries": n, "k": k,
            "recall_at_k": round(recall_sum / n, 4),
            "precision_at_k": round(prec_sum / n, 4),
            "mrr": round(rr_sum / n, 4),
            "per_query": per_q}
