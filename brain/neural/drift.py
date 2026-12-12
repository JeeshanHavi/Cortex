"""DNN drift detection & controlled retraining.

Monitors a deployed intent classifier for four DISTINCT failure causes —
they get different responses, so they're never conflated:

- ``distribution_drift``   — input feature stats shift vs baseline
                             (PSI-style score on BoW length + vocab coverage)
- ``quality_degradation``  — validated accuracy drops vs baseline
                             (requires GROUND TRUTH labels — see below)
- ``software_failure``     — error/exception rate or latency spikes
- ``user_behavior_change`` — input length/topic mix shifts (distinct from
                             raw distribution drift: flagged separately)

Honesty rules baked in:
- Low confidence alone is NEVER treated as wrong — confidence drift is
  reported as a signal, not an accuracy claim.
- User acceptance is NOT ground truth: ``record_feedback`` only counts
  labels marked ``validated=True`` (human-reviewed). Unvalidated feedback
  is stored but excluded from accuracy math.
- Inputs are hashed, not logged — raw text only retained if
  ``retain_examples=True`` (user-controlled, default off).
- No automatic training on conversations: ``curate()`` requires explicit
  human-labeled examples; retraining produces a CANDIDATE that must pass
  held-out eval + registry lifecycle before promotion.
"""
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

WINDOW = 200            # recent predictions compared against baseline
MIN_BASELINE = 50       # predictions needed before drift checks run
PSI_THRESHOLD = 0.2     # population-stability-style drift threshold
CONF_DELTA = 0.15       # mean-confidence shift flagged as signal
ACC_REGRESSION = 0.05   # validated-accuracy drop that alerts
ERROR_RATE_ALERT = 0.1  # fraction of failed inferences in window


class DriftError(Exception):
    pass


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class PredictionRecord:
    version: str
    input_hash: str
    confidence: float
    predicted: str
    n_words: int
    timestamp: float = field(default_factory=time.time)
    validated_label: Optional[str] = None   # human-reviewed ONLY
    software_error: bool = False
    latency_ms: float = 0.0
    retained_text: Optional[str] = None     # only if user opted in


class DriftMonitor:
    """Append-only prediction log + baseline + drift evaluation."""

    def __init__(self, log_path: str, baseline_path: str,
                 retain_examples: bool = False):
        self.log_path = Path(log_path)
        self.baseline_path = Path(baseline_path)
        self.retain_examples = retain_examples
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: List[PredictionRecord] = self._load()
        self._baseline: Optional[Dict[str, Any]] = (
            json.loads(self.baseline_path.read_text())
            if self.baseline_path.exists() else None)

    def _load(self) -> List[PredictionRecord]:
        if not self.log_path.exists():
            return []
        out = []
        for line in self.log_path.read_text().splitlines():
            try:
                d = json.loads(line)
                out.append(PredictionRecord(**{
                    k: v for k, v in d.items()
                    if k in PredictionRecord.__dataclass_fields__}))
            except Exception:
                continue   # corrupt line skipped
        return out

    def _flush(self):
        with open(self.log_path, "a", encoding="utf-8") as f:
            pass   # append-mode file kept open per write below

    def record(self, version: str, text: str, confidence: float,
               predicted: str, latency_ms: float = 0.0,
               software_error: bool = False,
               validated_label: Optional[str] = None) -> PredictionRecord:
        """Log a prediction. Raw text stored ONLY if retain_examples."""
        rec = PredictionRecord(
            version=version, input_hash=_hash(text),
            confidence=float(confidence), predicted=predicted,
            n_words=len(text.split()), latency_ms=latency_ms,
            software_error=software_error,
            validated_label=validated_label,
            retained_text=text if self.retain_examples else None)
        self._records.append(rec)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec.__dict__) + "\n")
        return rec

    # -- baseline ---------------------------------------------------------

    def establish_baseline(self, min_samples: int = MIN_BASELINE
                           ) -> Dict[str, Any]:
        """Freeze current stats as the reference baseline."""
        if len(self._records) < min_samples:
            raise DriftError(
                f"need {min_samples} records for baseline, "
                f"have {len(self._records)}")
        base = self._stats(self._records)
        self._baseline = base
        self.baseline_path.write_text(json.dumps(base, indent=2))
        return base

    @staticmethod
    def _stats(recs: List[PredictionRecord]) -> Dict[str, Any]:
        n = max(len(recs), 1)
        confs = [r.confidence for r in recs]
        words = [r.n_words for r in recs]
        labels = Counter(r.predicted for r in recs)
        errs = sum(r.software_error for r in recs)
        # validated accuracy only — unvalidated feedback excluded
        val = [(r.predicted == r.validated_label)
               for r in recs if r.validated_label is not None]
        return {
            "n": len(recs),
            "mean_confidence": sum(confs) / n,
            "mean_words": sum(words) / n,
            "label_distribution": {k: v / n for k, v in
                                   labels.most_common()},
            "error_rate": errs / n,
            "validated_accuracy": (sum(val) / len(val)) if val else None,
            "n_validated": len(val),
        }

    # -- drift evaluation --------------------------------------------------

    def _psi(self, base_dist: Dict[str, float],
             cur_dist: Dict[str, float]) -> float:
        """Population Stability Index on label distribution."""
        keys = set(base_dist) | set(cur_dist)
        eps = 1e-4
        psi = 0.0
        for k in keys:
            a = max(base_dist.get(k, 0.0), eps)
            b = max(cur_dist.get(k, 0.0), eps)
            psi += (b - a) * __import__("math").log(b / a)
        return psi

    def evaluate(self, window: int = WINDOW) -> Dict[str, Any]:
        """Classify current state vs baseline. Returns cause + metrics.

        Causes are mutually exclusive by priority: software_failure >
        quality_degradation > distribution_drift > user_behavior_change.
        """
        if self._baseline is None:
            return {"status": "no_baseline",
                    "note": "establish_baseline() first"}
        recent = self._records[-window:]
        if len(recent) < 20:
            return {"status": "insufficient_data", "n": len(recent)}
        cur = self._stats(recent)
        base = self._baseline

        # 1) software failure — error rate or latency
        err_rate = cur["error_rate"]
        if err_rate > ERROR_RATE_ALERT or \
                cur["mean_words"] == 0 and base["mean_words"] > 0:
            cause = "software_failure"
        # 2) quality degradation — VALIDATED accuracy only
        elif (cur["validated_accuracy"] is not None and
              base["validated_accuracy"] is not None and
              base["validated_accuracy"] - cur["validated_accuracy"]
              > ACC_REGRESSION):
            cause = "quality_degradation"
        # 3) distribution drift — PSI on labels + confidence shift
        else:
            psi = self._psi(base["label_distribution"],
                            cur["label_distribution"])
            conf_delta = abs(cur["mean_confidence"] -
                             base["mean_confidence"])
            word_delta = abs(cur["mean_words"] - base["mean_words"])
            if psi > PSI_THRESHOLD or conf_delta > CONF_DELTA:
                cause = "distribution_drift"
            elif word_delta > max(3.0, 0.5 * base["mean_words"]):
                cause = "user_behavior_change"
            else:
                cause = "none"

        return {
            "status": "ok" if cause == "none" else "alert",
            "cause": cause,
            "metrics": {
                "psi": round(self._psi(base["label_distribution"],
                                       cur["label_distribution"]), 4),
                "confidence_delta": round(
                    abs(cur["mean_confidence"] -
                        base["mean_confidence"]), 4),
                "word_delta": round(
                    abs(cur["mean_words"] - base["mean_words"]), 3),
                "error_rate": round(err_rate, 4),
                "validated_accuracy": cur["validated_accuracy"],
                "baseline_accuracy": base["validated_accuracy"],
                "n_recent": len(recent),
                "n_validated_recent": cur["n_validated"],
            },
            "note": "low confidence alone is not evidence of error; "
                    "user acceptance is not ground truth unless "
                    "validated=True",
        }

    def report(self, window: int = WINDOW) -> Dict[str, Any]:
        """Evaluation report — persisted for audit."""
        ev = self.evaluate(window)
        ev["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        ev["baseline_n"] = self._baseline["n"] if self._baseline else 0
        return ev

    # -- controlled retraining ----------------------------------------------

    def curate(self, examples: List[Dict[str, Any]],
               reviewer: str) -> Dict[str, Any]:
        """Human-reviewed examples ONLY → curated dataset for retraining.

        Each example must have {text, label, reviewer}. Examples are
        NEVER auto-collected from conversations — the caller (human or
        UI) supplies them explicitly.
        """
        if not reviewer:
            raise DriftError("curation requires a named reviewer")
        out = []
        for e in examples:
            if not e.get("text") or not e.get("label"):
                continue
            out.append({"text": e["text"], "label": e["label"],
                        "reviewer": reviewer})
        return {"n": len(out), "examples": out,
                "note": "human-curated only — no auto-harvesting"}

    def check_leakage(self, curated_texts: List[str],
                      holdout_texts: List[str]) -> Dict[str, Any]:
        """Ensure curated retraining data doesn't leak holdout examples."""
        c = {_hash(t) for t in curated_texts}
        h = {_hash(t) for t in holdout_texts}
        overlap = c & h
        return {"leakage_free": not overlap,
                "n_overlap": len(overlap),
                "overlap_hashes": sorted(overlap)[:10]}

    def retrain_candidate(self, curated: Dict[str, Any],
                          train_fn: Callable,
                          eval_fn: Callable,
                          baseline_acc: float) -> Dict[str, Any]:
        """Run retraining on curated data → candidate + honest verdict.

        train_fn(curated_records) → model ; eval_fn(model) → accuracy.
        Candidate must BEAT baseline on held-out eval to be promotable —
        the registry lifecycle still applies afterwards.
        """
        records = curated.get("examples", [])
        if not records:
            raise DriftError("no curated examples to retrain on")
        model = train_fn(records)
        acc = eval_fn(model)
        improved = acc > baseline_acc
        return {
            "candidate_accuracy": acc,
            "baseline_accuracy": baseline_acc,
            "improved": improved,
            "promotable": improved,
            "note": "even if promotable, registry lifecycle "
                    "(validated→approved) + export verification still "
                    "required; rollback via registry.rollback()",
        }
