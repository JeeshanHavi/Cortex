"""NLP error analysis & dataset builder.

Tooling for evaluating/improving language components — intent
classification, entity extraction, segmentation, reference resolution.

Honesty rules:
- Model outputs and user interactions are NEVER auto-ground-truth:
  every example needs an explicit annotator verdict
  (correct/incorrect/ambiguous/unsupported).
- Sensitive text redacted by default; raw text retained only with
  ``retain_text=True`` per-dataset authorization.
- Dedup + leakage checks (via brain/neural/datapipe) before any
  train/eval export.
- Improvement priorities come from measured error frequency/severity,
  not assumed complexity.
"""
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

VERDICTS = ("correct", "incorrect", "ambiguous", "unsupported")
_ERROR_CATEGORIES = ("wrong_intent", "missed_entity", "spurious_entity",
                     "bad_segmentation", "wrong_reference",
                     "unsupported_input", "other")

_REDACT = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|\b\d{3}[- ]?\d{3}[- ]?"
    r"\d{4}\b|\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")


class EvalError(Exception):
    pass


def _redact(text: str) -> str:
    return _REDACT.sub("[REDACTED]", text)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class Annotation:
    id: str
    task: str                       # intent|entity|segment|reference
    input_hash: str
    input_text: str = ""            # only if retain_text authorized
    gold: Optional[str] = None
    prediction: Optional[str] = None
    verdict: str = "ambiguous"
    error_category: Optional[str] = None
    annotator: str = ""
    notes: str = ""
    timestamp: float = field(default_factory=time.time)


class DatasetBuilder:
    """Versioned annotation store for one NLP task."""

    def __init__(self, root: str, task: str, version: str = "1.0",
                 guidelines: str = "", retain_text: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.version = version
        self.guidelines = guidelines
        self.retain_text = retain_text
        self._path = self.root / f"{task}@{version}.jsonl"
        self._anns: List[Annotation] = self._load()
        # label-change history: {input_hash: [(old,new,annotator,ts)]}
        self._changes_path = self.root / f"{task}@{version}.changes.json"
        self._changes: Dict[str, list] = (
            json.loads(self._changes_path.read_text())
            if self._changes_path.exists() else {})

    def _load(self) -> List[Annotation]:
        if not self._path.exists():
            return []
        out = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                out.append(Annotation(**{
                    k: v for k, v in d.items()
                    if k in Annotation.__dataclass_fields__}))
            except Exception:
                continue
        return out

    def _flush(self):
        with open(self._path, "w", encoding="utf-8") as f:
            for a in self._anns:
                f.write(json.dumps(a.__dict__) + "\n")

    # -- annotation ---------------------------------------------------------

    def add(self, text: str, prediction: Optional[str] = None,
            gold: Optional[str] = None, verdict: str = "ambiguous",
            error_category: Optional[str] = None,
            annotator: str = "", notes: str = "") -> Annotation:
        if verdict not in VERDICTS:
            raise EvalError(f"verdict must be one of {VERDICTS}")
        if error_category and error_category not in _ERROR_CATEGORIES:
            raise EvalError(f"bad error_category {error_category}")
        h = _hash(text)
        # label-change tracking: same input re-annotated with different gold
        existing = [a for a in self._anns if a.input_hash == h]
        if existing and gold is not None:
            prev = existing[-1].gold
            if prev is not None and prev != gold:
                self._changes.setdefault(h, []).append(
                    {"old": prev, "new": gold, "annotator": annotator,
                     "ts": time.time()})
        ann = Annotation(
            id=h[:12] + f"-{len(self._anns)}", task=self.task,
            input_hash=h,
            input_text=text if self.retain_text else _redact(text),
            gold=gold, prediction=prediction, verdict=verdict,
            error_category=error_category, annotator=annotator,
            notes=notes)
        self._anns.append(ann)
        self._flush()
        self._changes_path.write_text(json.dumps(self._changes))
        return ann

    def import_examples(self, path: str) -> int:
        """Import labeled JSONL: {text, gold, prediction?, verdict?}."""
        n = 0
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            self.add(d["text"], prediction=d.get("prediction"),
                     gold=d.get("gold"),
                     verdict=d.get("verdict", "ambiguous"),
                     error_category=d.get("error_category"),
                     annotator=d.get("annotator", "import"))
            n += 1
        return n

    # -- review queue ---------------------------------------------------------

    def review_queue(self) -> List[Annotation]:
        """Examples needing human attention: incorrect, ambiguous,
        unsupported, or model-disagreement (prediction != gold)."""
        return [a for a in self._anns
                if a.verdict in ("incorrect", "ambiguous",
                                 "unsupported")
                or (a.prediction and a.gold and
                    a.prediction != a.gold)]

    # -- metrics & reports ------------------------------------------------------

    def error_report(self) -> Dict[str, Any]:
        """Per-class metrics + confusion + error categories + cases."""
        labeled = [a for a in self._anns
                   if a.verdict == "correct" or
                   (a.gold and a.prediction)]
        cats = Counter(a.error_category for a in self._anns
                       if a.error_category)
        verdicts = Counter(a.verdict for a in self._anns)
        # per-class precision/recall on gold vs prediction
        labels = sorted({a.gold for a in labeled if a.gold})
        per_class = {}
        for lab in labels:
            tp = sum(1 for a in labeled if a.gold == lab and
                     a.prediction == lab)
            fp = sum(1 for a in labeled if a.prediction == lab and
                     a.gold != lab)
            fn = sum(1 for a in labeled if a.gold == lab and
                     a.prediction != lab)
            p = tp / (tp + fp) if tp + fp else 0
            r = tp / (tp + fn) if tp + fn else 0
            per_class[lab] = {"precision": round(p, 3),
                              "recall": round(r, 3),
                              "support": tp + fn}
        # confusion pairs (top 10)
        conf = Counter((a.gold, a.prediction) for a in labeled
                       if a.gold and a.prediction and
                       a.gold != a.prediction)
        return {
            "task": self.task, "version": self.version,
            "n_annotations": len(self._anns),
            "verdicts": dict(verdicts),
            "per_class": per_class,
            "error_categories": dict(cats.most_common()),
            "top_confusions": [{"gold": g, "pred": p, "n": n}
                               for (g, p), n in conf.most_common(10)],
            "label_changes": sum(len(v) for v in
                                 self._changes.values()),
        }

    def prioritize(self) -> List[Dict[str, Any]]:
        """Rank improvement targets by error frequency × severity.
        Severity: incorrect=3, unsupported=2, ambiguous=1."""
        sev = {"incorrect": 3, "unsupported": 2, "ambiguous": 1,
               "correct": 0}
        scores = Counter()
        for a in self._anns:
            cat = a.error_category or a.verdict
            scores[cat] += sev.get(a.verdict, 1)
        return [{"target": k, "score": v}
                for k, v in scores.most_common()]

    # -- export with dedup + leakage -------------------------------------------

    def export(self, path: str, split_seed: int = 0) -> Dict[str, Any]:
        """Export reviewed (gold-labeled, verdict=correct/incorrect)
        examples as train/val/test JSONL with dedup + leakage check."""
        from brain.neural import datapipe as dp
        usable = [a for a in self._anns
                  if a.gold is not None and
                  a.verdict in ("correct", "incorrect")]
        records = [{"text": a.input_text, "label": a.gold,
                    "_hash": a.input_hash} for a in usable]
        # dedup by input_hash — keep first
        seen, deduped = set(), []
        for r in records:
            if r["_hash"] not in seen:
                seen.add(r["_hash"])
                deduped.append({"text": r["text"], "label": r["label"]})
        if len(deduped) < 10:
            raise EvalError(
                f"only {len(deduped)} unique labeled examples — need "
                f">=10 for a meaningful split")
        splits = dp.split_records(deduped, seed=split_seed)
        leak = dp.leakage_check(splits)
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        counts = {}
        for name, recs in splits.items():
            fp = out / f"{name}.jsonl"
            with open(fp, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[name] = len(recs)
        return {"exported": counts, "leakage_free":
                leak["leakage_free"], "duplicates_removed":
                len(records) - len(deduped),
                "note": "only verdict∈{correct,incorrect} with gold "
                        "labels exported — ambiguous/unsupported stay "
                        "in review queue"}

    # -- agreement -----------------------------------------------------------------

    def agreement(self, annotator_a: str,
                  annotator_b: str) -> Dict[str, Any]:
        """Simple agreement rate between two annotators on shared
        input_hashes (Cohen's kappa would need full cross-tab — reported
        honestly as raw agreement)."""
        a_map = {a.input_hash: a for a in self._anns
                 if a.annotator == annotator_a}
        b_map = {a.input_hash: a for a in self._anns
                 if a.annotator == annotator_b}
        shared = set(a_map) & set(b_map)
        if not shared:
            return {"agreement": None, "n_shared": 0,
                    "note": "no overlapping annotations"}
        agree = sum(1 for h in shared
                    if a_map[h].gold == b_map[h].gold and
                    a_map[h].verdict == b_map[h].verdict)
        return {"agreement": round(agree / len(shared), 3),
                "n_shared": len(shared),
                "note": "raw agreement rate — not chance-corrected"}
