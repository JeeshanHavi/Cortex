"""Explainable NLP decisions & confidence calibration.

Wraps intent-classification / entity-extraction results with structured
diagnostics — NEVER fabricated natural-language explanations. A regex
rule can't "explain" itself beyond naming the pattern; a DNN softmax is
a score, not a probability until calibrated on held-out data.

Honesty rules:
- ``confidence`` is stored AS-IS plus ``calibrated`` flag — calibration
  only exists after ``Calibrator.fit()`` on labeled held-out data.
- Confidence ≠ correctness ≠ authorization — three separate fields.
- Privacy: input stored as hash + non-sensitive features only (length,
  script, language, n_entities) — never raw user text.
- ``debug_summary()`` is compact — diagnostics aid debugging without
  turning production responses into technical dumps.
"""
import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

N_BINS = 10
MIN_CALIBRATION_SAMPLES = 30


class ExplainError(Exception):
    pass


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class DecisionRecord:
    """One classification/extraction decision with full diagnostics."""
    task: str                          # intent|entity|segment|...
    input_hash: str
    component: str                     # rules|dnn|llm|regex|none
    model_version: str                 # ruleset/taxonomy/model version
    features: Dict[str, Any]           # NON-sensitive only
    raw_confidence: float
    calibrated_confidence: Optional[float] = None
    calibrated: bool = False
    validation: str = "n/a"            # ok|failed|skipped|unknown
    fallback_reason: Optional[str] = None
    outcome: str = ""                  # intent label / entity types
    correct: Optional[bool] = None     # filled when ground truth known
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


# ---------------------------------------------------------------------------
# Calibration — confidence → empirical accuracy on held-out data
# ---------------------------------------------------------------------------

class Calibrator:
    """Binned confidence calibration (reliability diagram in code).

    fit() on {(confidence, correct)} held-out samples → per-bin
    empirical accuracy. calibrate(conf) returns the bin's empirical
    accuracy — honest because it's MEASURED, not assumed. Requires
    MIN_CALIBRATION_SAMPLES or reports uncalibrated.
    """

    def __init__(self, min_samples: int = MIN_CALIBRATION_SAMPLES):
        self.min_samples = min_samples
        self.bins: Dict[int, Dict[str, float]] = {}
        self.n = 0
        self.fitted = False

    def fit(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """samples: [{"confidence": float, "correct": bool}]"""
        if len(samples) < self.min_samples:
            return {"fitted": False,
                    "reason": f"need >={self.min_samples} samples, "
                              f"have {len(samples)}"}
        self.bins = defaultdict(lambda: {"n": 0, "correct": 0})
        for s in samples:
            c = max(0.0, min(1.0, float(s["confidence"])))
            b = min(int(c * N_BINS), N_BINS - 1)
            self.bins[b]["n"] += 1
            self.bins[b]["correct"] += bool(s["correct"])
        self.n = len(samples)
        self.fitted = True
        return {"fitted": True, "n": self.n,
                "bins": {b: {"n": v["n"],
                             "accuracy": round(v["correct"] / v["n"], 3)}
                         for b, v in sorted(self.bins.items())}}

    def calibrate(self, confidence: float) -> Optional[float]:
        """Map raw confidence → empirical accuracy. None if unfit."""
        if not self.fitted:
            return None
        b = min(int(max(0.0, min(1.0, confidence)) * N_BINS), N_BINS - 1)
        v = self.bins.get(b)
        if not v or v["n"] < 3:      # sparse bin → fall back to neighbor
            for delta in (1, -1, 2, -2):
                v = self.bins.get(b + delta)
                if v and v["n"] >= 3:
                    break
            else:
                return None
        return v["correct"] / v["n"]

    def calibration_error(self) -> Optional[float]:
        """Mean |confidence - empirical accuracy| — lower is better."""
        if not self.fitted:
            return None
        errs = []
        for b, v in self.bins.items():
            if v["n"]:
                mid = (b + 0.5) / N_BINS
                errs.append(abs(mid - v["correct"] / v["n"]))
        return round(sum(errs) / len(errs), 4) if errs else None


# ---------------------------------------------------------------------------
# Diagnostics wrapper
# ---------------------------------------------------------------------------

class Explainer:
    """Produces DecisionRecords from classifier/extractor outputs."""

    def __init__(self, calibrator: Optional[Calibrator] = None):
        self.calibrator = calibrator or Calibrator()
        self.records: List[DecisionRecord] = []

    @staticmethod
    def _features(text: str, lang: str = "en") -> Dict[str, Any]:
        """NON-sensitive features only — no raw text, no entities."""
        return {
            "input_hash": _hash(text),
            "char_len": len(text),
            "word_count": len(text.split()),
            "language": lang,
            "has_digits": any(c.isdigit() for c in text),
            "has_url": bool(__import__("re").search(r"https?://|www\.",
                                                  text)),
        }

    def explain_intent(self, text: str, result,
                       lang: str = "en",
                       model_version: str = "taxonomy_v1") -> DecisionRecord:
        """Explain an IntentResult — structured evidence only."""
        cal = self.calibrator.calibrate(result.confidence) \
            if self.calibrator.fitted else None
        rec = DecisionRecord(
            task="intent",
            input_hash=_hash(text),
            component=result.source,
            model_version=model_version,
            features=self._features(text, lang),
            raw_confidence=result.confidence,
            calibrated_confidence=cal,
            calibrated=cal is not None,
            validation="ok" if not result.is_unknown else "unknown",
            fallback_reason=("; ".join(result.evidence)
                             if result.is_unknown else None),
            outcome=result.intent,
        )
        self.records.append(rec)
        return rec

    def explain_entities(self, text: str, entities: List,
                         lang: str = "en") -> DecisionRecord:
        """Explain an entity-extraction pass."""
        types = [e.type for e in entities]
        untrusted = sum(1 for e in entities if e.untrusted)
        rec = DecisionRecord(
            task="entity",
            input_hash=_hash(text),
            component="regex+optional_llm",
            model_version="entities_v1",
            features={**self._features(text, lang),
                      "n_entities": len(entities),
                      "entity_types": sorted(set(types)),
                      "n_untrusted": untrusted},
            raw_confidence=(min(e.confidence for e in entities)
                            if entities else 0.0),
            calibrated=False,          # per-entity confs aren't probs
            validation=("ok" if entities else "empty"),
            outcome=",".join(types) if types else "none",
        )
        self.records.append(rec)
        return rec

    # -- aggregate diagnostics -------------------------------------------------

    def calibration_report(self) -> Dict[str, Any]:
        return {
            "fitted": self.calibrator.fitted,
            "n": self.calibrator.n,
            "bins": {b: {"n": v["n"],
                         "accuracy": round(v["correct"] / v["n"], 3)}
                     for b, v in sorted(self.calibrator.bins.items())},
            "calibration_error": self.calibrator.calibration_error(),
            "note": "calibration measured on held-out data only — "
                    "confidence is NOT correctness or authorization",
        }

    def accuracy_by_confidence(self) -> Dict[str, Any]:
        """Once ground truth arrives (correct field), compute
        reliability: does high confidence actually mean correct?"""
        labeled = [r for r in self.records if r.correct is not None]
        if not labeled:
            return {"n": 0, "note": "no ground-truth labels yet"}
        buckets = defaultdict(lambda: [0, 0])
        for r in labeled:
            b = min(int(r.raw_confidence * N_BINS), N_BINS - 1)
            buckets[b][0] += 1
            buckets[b][1] += r.correct
        return {"n": len(labeled),
                "reliability": {b: {"n": v[0],
                                    "accuracy": round(v[1] / v[0], 3)}
                                for b, v in sorted(buckets.items())}}

    def debug_summary(self, last_n: int = 10) -> Dict[str, Any]:
        """Compact recent-decision digest — debugging aid, not a report."""
        recent = self.records[-last_n:]
        return {
            "n_records": len(self.records),
            "recent": [{"task": r.task, "component": r.component,
                        "outcome": r.outcome[:40],
                        "conf": round(r.raw_confidence, 3),
                        "calibrated": r.calibrated,
                        "validation": r.validation}
                       for r in recent],
            "calibration_error": self.calibrator.calibration_error(),
        }
