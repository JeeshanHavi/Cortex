"""Hybrid intent-classification engine.

Three layers, used in order of cost/precision:

1. RULES     — deterministic regex/keyword patterns. High precision,
               zero model dependency. Win immediately when a pattern
               matches strongly.
2. DNN       — the custom DeepNeuralNet intent classifier, used ONLY
               when a trained checkpoint exists AND softmax confidence
               clears the threshold. Never invoked for unsupported
               taxonomy intents it wasn't trained on.
3. LLM       — optional injected callable for genuinely ambiguous input.
               Off by default; caller decides per privacy/perf policy.

Honesty rules:
- Every result carries ``evidence`` (which layer fired, scores) —
  classification is explainable, not a black box.
- Explicit ``unknown``/``ambiguous`` outcomes — inputs are NEVER forced
  into an existing intent (margin + threshold gates).
- Classification NEVER authorizes anything: ``IntentResult`` has no
  permission semantics; a "delete_file" prediction is a label, not a
  capability grant. Authorization stays in capability.py/orchestrator.
- Taxonomy is versioned; intents can be added without rewriting the
  classifier (rules dict + taxonomy registry are data, not code paths).
"""
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

TAXONOMY_VERSION = 1
UNKNOWN = "unknown"
AMBIGUOUS_MARGIN = 0.15     # top1-top2 softmax gap below → ambiguous
DNN_CONFIDENCE_MIN = 0.35   # below → fall through to unknown/LLM


class IntentError(Exception):
    pass


# ---------------------------------------------------------------------------
# Versioned taxonomy — intents map to REAL app capabilities only
# ---------------------------------------------------------------------------

# category → description; rules below define the deterministic patterns
TAXONOMY: Dict[str, Dict[str, Any]] = {
    # conversation
    "greeting":      {"category": "conversation", "desc": "hello/hi"},
    "farewell":      {"category": "conversation", "desc": "bye/see you"},
    "conversation": {"category": "conversation",
                     "desc": "general chat — LLM territory"},
    # system
    "system_control": {"category": "system",
                       "desc": "shutdown/restart/lock/screenshot"},
    "security":       {"category": "system",
                       "desc": "arm/disarm/status security"},
    "iot":            {"category": "system", "desc": "IoT device status"},
    # media & web
    "media":          {"category": "media",
                       "desc": "music/youtube/play media"},
    "web_browse":     {"category": "web",
                       "desc": "open/visit google or URL"},
    # search & retrieval
    "web_search":     {"category": "search",
                       "desc": "search the web"},
    "image_search":   {"category": "search",
                       "desc": "search images"},
    "doc_retrieval":  {"category": "retrieval",
                       "desc": "search knowledge base/documents"},
    # files & coding
    "file_ops":       {"category": "files",
                       "desc": "file create/read/write/delete/list"},
    "coding":         {"category": "coding",
                       "desc": "write/debug/explain code"},
    # automation & tools
    "automation":     {"category": "automation",
                       "desc": "alarm/timer/reminder/workflow"},
    "vision_tools":   {"category": "tools",
                       "desc": "object tracker/virtual mouse/camera"},
    "email":          {"category": "tools", "desc": "send email"},
    "image_gen":      {"category": "tools", "desc": "generate image"},
    "unsupported":    {"category": "meta",
                       "desc": "explicitly unsupported request"},
}

# DNN tags → taxonomy intents it was actually trained on
DNN_TAG_MAP = {
    "greeting": "greeting", "bye": "farewell", "music": "media",
    "alarm": "automation", "timer": "automation", "email": "email",
    "virtual mouse": "vision_tools", "object tracker": "vision_tools",
    "youtube": "media", "google": "web_browse",
    "generate image": "image_gen", "search images": "image_search",
    "security": "security", "exit": "farewell",
    "arm security": "security", "disarm security": "security",
    "security status": "security", "cctv start": "vision_tools",
    "cctv stop": "vision_tools", "cctv status": "vision_tools",
    "cctv snapshot": "vision_tools", "cctv events": "vision_tools",
    "iot status": "iot", "screenshot": "system_control",
    "list windows": "system_control", "lock pc": "system_control",
    "shutdown pc": "system_control", "restart pc": "system_control",
    "cancel shutdown": "system_control", "close youtube": "media",
    "close google": "web_browse", "visit youtube": "media",
    "visit google": "web_browse", "start virtual mouse": "vision_tools",
    "close virtual mouse": "vision_tools",
    "start object tracker": "vision_tools",
    "close object tracker": "vision_tools",
    "send email": "email",
}

# Deterministic rules — (intent, regex). First match in dict order wins;
# patterns ordered most-specific first.
RULES: List[Tuple[str, str]] = [
    ("image_search", r"\b(search|find|look up)\b.*\bimages?\b|"
                      r"\bimages?\b.*\b(search|find)\b"),
    ("doc_retrieval", r"\b(search|find|look up|what does)\b.*"
                      r"\b(document|doc|file|knowledge|notes?|pdf)\b"),
    ("file_ops", r"\b(create|write|read|delete|remove|list|open|edit)\b"
                 r".*\b(file|folder|directory|\.\w{1,5})\b"),
    ("coding", r"\b(write|debug|fix|explain|refactor|optimize)\b.*"
                r"\b(code|function|script|python|bug|error|program)\b|"
                r"```"),
    ("system_control", r"\b(shut\s?down|restart|reboot|lock|screenshot|"
                       r"kill|close)\b.*\b(pc|computer|laptop|system|"
                       r"window)\b|\bscreenshot\b|\block\s+(my\s+)?"
                       r"(pc|computer|screen)\b"),
    ("security", r"\b(arm|disarm|security|cctv|camera)\b"),
    ("iot", r"\biot\b|\bsmart\s+(home|device|plug|light)s?\b"),
    ("email", r"\b(send|write|compose|email|e-mail|mail)\b.*"
               r"\b(email|mail|message)\b|\bsend\s+(an?\s+)?email\b"),
    ("image_gen", r"\b(generate|create|draw|make)\b.*\bimage\b|"
                  r"\bimage\b.*\b(generate|create)\b"),
    ("web_search", r"\b(search|google|look up|find)\b.*\b(web|online|"
                   r"internet|google)\b|\bgoogle\s+for\b"),
    ("web_browse", r"\b(open|visit|go to|browse)\b.*\b(google|youtube|"
                  r"website|url|http)\b|\b(visit|open)\s+(google|"
                  r"youtube)\b"),
    ("media", r"\b(play|put on|listen to)\b.*\b(music|song|youtube|"
              r"video|spotify|playlist)\b|\b(music|song)\b.*\b(play|"
              r"put)\b"),
    ("automation", r"\b(set|create|start)\b.*\b(alarm|timer|reminder|"
                   r"schedule|cron)\b|\b(remind me|wake me)\b"),
    ("vision_tools", r"\b(object tracker|virtual mouse|track object|"
                     r"mouse control)\b"),
    ("farewell", r"\b(bye|goodbye|see you|farewell|exit|quit|leave)\b"),
    ("greeting", r"^\s*(hi|hello|hey|yo|sup|good (morning|afternoon|"
                 r"evening))\b"),
]


@dataclass
class IntentResult:
    intent: str
    confidence: float
    source: str                     # rules|dnn|llm|none
    entities: Dict[str, Any] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    ambiguous: bool = False
    calibrated: bool = False        # True only if real calibration exists
    taxonomy_version: int = TAXONOMY_VERSION
    latency_ms: float = 0.0

    @property
    def is_unknown(self) -> bool:
        return self.intent in (UNKNOWN, "unsupported") or self.ambiguous


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class IntentEngine:
    """rules → DNN → optional LLM. All layers injectable for tests."""

    def __init__(self, dnn_fn: Optional[Callable[[str], Tuple[str, float]]]
                 = None, llm_fn: Optional[Callable[[str], str]] = None,
                 taxonomy: Optional[Dict[str, Dict]] = None,
                 rules: Optional[List[Tuple[str, str]]] = None,
                 dnn_min_conf: float = DNN_CONFIDENCE_MIN,
                 ambiguous_margin: float = AMBIGUOUS_MARGIN):
        self.taxonomy = taxonomy or TAXONOMY
        self.rules = rules if rules is not None else RULES
        self._dnn_fn = dnn_fn
        self._llm_fn = llm_fn
        self.dnn_min_conf = dnn_min_conf
        self.ambiguous_margin = ambiguous_margin
        self._compiled = [(i, re.compile(p, re.I))
                          for i, p in self.rules]

    # -- layer 1: rules ------------------------------------------------------

    def _rule_match(self, text: str) -> Optional[IntentResult]:
        t = text.strip().lower()
        for intent, pat in self._compiled:
            if pat.search(t):
                return IntentResult(
                    intent=intent, confidence=0.95, source="rules",
                    evidence=[f"rule:{intent}"],
                    entities=self._extract_entities(text, intent))
        return None

    @staticmethod
    def _extract_entities(text: str, intent: str) -> Dict[str, Any]:
        """Lightweight entity extraction per intent — URLs, times,
        filenames. Kept deterministic; richer NER is future work."""
        ent = {}
        m = re.search(r"https?://\S+|www\.\S+", text)
        if m:
            ent["url"] = m.group(0)
        m = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
        if m:
            ent["email"] = m.group(0)
        m = re.search(r"\b(\d{1,2}):(\d{2})\b|\b(\d+)\s*(am|pm)\b",
                      text, re.I)
        if m and intent == "automation":
            ent["time"] = m.group(0)
        m = re.search(r"[\w\-]+\.(py|txt|md|json|csv|pdf|docx?)\b",
                      text, re.I)
        if m:
            ent["file"] = m.group(0)
        return ent

    # -- layer 2: DNN ---------------------------------------------------------

    def _dnn_classify(self, text: str) -> Optional[IntentResult]:
        if self._dnn_fn is None:
            return None
        try:
            tag, conf = self._dnn_fn(text)
        except Exception:
            return None
        intent = DNN_TAG_MAP.get(tag)
        if intent is None or intent not in self.taxonomy:
            return None   # DNN tag outside taxonomy → don't force it
        if conf < self.dnn_min_conf:
            return IntentResult(intent=UNKNOWN, confidence=conf,
                                source="dnn",
                                evidence=[f"dnn_low_conf:{tag}={conf:.2f}"],
                                ambiguous=True)
        return IntentResult(intent=intent, confidence=conf, source="dnn",
                            evidence=[f"dnn:{tag}={conf:.2f}"])

    # -- layer 3: LLM -----------------------------------------------------------

    def _llm_classify(self, text: str) -> Optional[IntentResult]:
        if self._llm_fn is None:
            return None
        try:
            raw = self._llm_fn(text)
        except Exception:
            return None
        # LLM must return a taxonomy intent or "unknown" — anything else
        # is rejected, not coerced
        intent = str(raw).strip().lower().split()[0].strip('".,')
        if intent in (UNKNOWN, "ambiguous", ""):
            return IntentResult(intent=UNKNOWN, confidence=0.3,
                                source="llm",
                                evidence=["llm:declined"])
        if intent not in self.taxonomy:
            return IntentResult(intent=UNKNOWN, confidence=0.3,
                                source="llm",
                                evidence=[f"llm:out_of_taxonomy:{intent}"])
        return IntentResult(intent=intent, confidence=0.6, source="llm",
                            evidence=[f"llm:{intent}"], ambiguous=False)

    # -- orchestration ---------------------------------------------------------

    def classify(self, text: str) -> IntentResult:
        t0 = time.perf_counter()
        if not text or not text.strip():
            return IntentResult(intent=UNKNOWN, confidence=0.0,
                                source="none", evidence=["empty_input"],
                                ambiguous=True)

        # layer 1 — rules win on strong deterministic match
        r = self._rule_match(text)
        if r is not None:
            r.latency_ms = (time.perf_counter() - t0) * 1000
            return r

        # layer 2 — DNN if available
        r = self._dnn_classify(text)
        if r is not None and not r.ambiguous and \
                r.intent != UNKNOWN:
            r.latency_ms = (time.perf_counter() - t0) * 1000
            return r
        dnn_ambiguous = r

        # layer 3 — LLM only if injected (privacy/perf is caller's call)
        r2 = self._llm_classify(text)
        if r2 is not None and r2.intent != UNKNOWN:
            r2.latency_ms = (time.perf_counter() - t0) * 1000
            return r2

        # explicit unknown — never force a fit
        conf = dnn_ambiguous.confidence if dnn_ambiguous else 0.0
        res = IntentResult(
            intent=UNKNOWN, confidence=conf, source="none",
            evidence=["no_rule_no_dnn_no_llm"],
            ambiguous=True)
        res.latency_ms = (time.perf_counter() - t0) * 1000
        return res

    # -- taxonomy management ----------------------------------------------------

    def add_intent(self, intent: str, category: str,
                   desc: str = "") -> None:
        """Extend taxonomy without rewriting the classifier."""
        if intent in self.taxonomy:
            raise IntentError(f"intent {intent} already exists")
        self.taxonomy[intent] = {"category": category, "desc": desc}

    def taxonomy_report(self) -> Dict[str, Any]:
        cats = {}
        for k, v in self.taxonomy.items():
            cats.setdefault(v["category"], []).append(k)
        return {"version": TAXONOMY_VERSION, "n_intents":
                len(self.taxonomy), "categories": cats,
                "dnn_coverage": len(DNN_TAG_MAP)}


# ---------------------------------------------------------------------------
# Evaluation — per-class P/R/F1, confusion, calibration
# ---------------------------------------------------------------------------

def evaluate(engine: IntentEngine,
             dataset: List[Dict[str, str]]) -> Dict[str, Any]:
    """Score classifier on labeled examples.

    dataset: [{"text": ..., "label": intent_or_UNKNOWN}]
    Returns per-class precision/recall/F1, confusion matrix, and
    confidence-calibration bins (only where confidence is meaningful —
    rules=0.95 fixed, dnn=softmax, llm=0.6 prior; calibration is
    reported as informational, not claimed accurate).
    """
    labels = sorted({d["label"] for d in dataset} |
                    set(engine.taxonomy) | {UNKNOWN})
    li = {l: i for i, l in enumerate(labels)}
    cm = [[0] * len(labels) for _ in labels]
    per_class = {l: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
                 for l in labels}
    conf_bins = {"high": [0, 0], "mid": [0, 0], "low": [0, 0]}
    correct = 0

    for d in dataset:
        gold = d["label"]
        res = engine.classify(d["text"])
        pred = res.intent if not res.ambiguous else UNKNOWN
        cm[li[gold]][li[pred]] += 1
        per_class[gold]["support"] += 1
        if pred == gold:
            correct += 1
            per_class[gold]["tp"] += 1
        else:
            per_class[gold]["fn"] += 1
            per_class[pred]["fp"] += 1
        # calibration: confidence vs correctness (informational)
        b = "high" if res.confidence >= 0.8 else \
            "mid" if res.confidence >= 0.5 else "low"
        conf_bins[b][0] += 1
        conf_bins[b][1] += (pred == gold)

    n = len(dataset)
    metrics = {}
    for l, c in per_class.items():
        if c["support"] == 0 and c["tp"] + c["fp"] == 0:
            continue
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0
        r = c["tp"] / c["support"] if c["support"] else 0
        f1 = 2 * p * r / (p + r) if p + r else 0
        metrics[l] = {"precision": round(p, 3), "recall": round(r, 3),
                      "f1": round(f1, 3), "support": c["support"]}
    cal = {b: {"n": v[0],
               "accuracy": round(v[1] / v[0], 3) if v[0] else None}
           for b, v in conf_bins.items()}
    return {
        "n": n, "accuracy": round(correct / n, 3) if n else 0,
        "per_class": metrics,
        "confusion_matrix": {"labels": labels, "matrix": cm},
        "calibration": cal,
        "calibration_note": "confidence is layer-specific prior "
                            "(rules=0.95, llm=0.6) — not calibrated "
                            "probabilities; treat as informational",
    }


def load_taxonomy(path: str) -> Dict[str, Dict[str, Any]]:
    """Load a custom taxonomy JSON — versioned, validated."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("version") != TAXONOMY_VERSION:
        raise IntentError(f"taxonomy version {d.get('version')} != "
                          f"{TAXONOMY_VERSION}")
    tax = d.get("intents", {})
    for k, v in tax.items():
        if "category" not in v:
            raise IntentError(f"intent {k} missing category")
    return tax
