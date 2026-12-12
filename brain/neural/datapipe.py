"""Dataset quality & data pipeline for the custom DNN / NLP components.

Layers: raw → cleaned → split (train/val/test), each versioned and
fingerprinted so experiments reproduce exactly.

- Adapters: ``JSONLinesAdapter`` streams large inputs without loading
  all records into RAM; ``RecordsAdapter`` wraps in-memory lists;
  ``IntentPatternsAdapter`` reads the project's intents.json format.
- Validation: schema checks, missing/invalid labels, empty text,
  duplicate detection (normalized-text hash), class balance.
- Splits: deterministic seeded split at the RECORD level; leakage check
  flags duplicate text appearing across splits.
- Quality report: balance, missing labels, duplicates, invalid records,
  suspicious length-vs-label correlation, split leakage.
- Preprocessing is versioned and shared: ``Preprocessor`` produces a spec
  dict stored with the dataset version AND consumable by
  brain/neural/export.py manifests — train/inference can't silently drift.
- Privacy: license/privacy fields on every version; ``delete()`` removes
  stored artifacts and honors deletion requirements.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

_WS = re.compile(r"\s+")


class DataPipeError(Exception):
    pass


def _norm(text: str) -> str:
    return _WS.sub(" ", (text or "").strip().lower())


def _fingerprint(records: Iterable[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda d: json.dumps(d, sort_keys=True)):
        h.update(json.dumps(r, sort_keys=True).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Adapters — raw record sources
# ---------------------------------------------------------------------------

class RecordsAdapter:
    """In-memory list of {text, label} records."""
    def __init__(self, records: List[Dict[str, Any]]):
        self.records = records

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        yield from self.records


class JSONLinesAdapter:
    """Streams .jsonl — one JSON object per line. Large-file safe."""
    def __init__(self, path: str):
        self.path = Path(path)

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        with open(self.path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    yield {"_invalid": True, "_line": i,
                           "_error": str(e)}


class IntentPatternsAdapter:
    """Reads the project's intents.json → one record per pattern.

    intents.json: {"intents": [{"tag": ..., "patterns": [...]}]}
    Emits {"text": pattern, "label": tag}.
    """
    def __init__(self, path: str):
        self.path = Path(path)

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        for intent in data.get("intents", []):
            tag = intent.get("tag", "")
            for pat in intent.get("patterns", []):
                yield {"text": pat, "label": tag}


# ---------------------------------------------------------------------------
# Preprocessing — versioned, shared train/inference
# ---------------------------------------------------------------------------

class Preprocessor:
    """Named, versioned transform chain applied to record text.

    ``spec()`` returns a JSON-safe description stored with the dataset
    version and exported into model manifests — the SAME spec must be
    used at inference time (checked by ``spec_matches``).
    """
    def __init__(self, name: str = "bow_v1", version: int = 1,
                 lowercase: bool = True, strip_punct: bool = True):
        self.name = name
        self.version = version
        self.lowercase = lowercase
        self.strip_punct = strip_punct
        self._punct = set(",?/.!")

    def transform(self, text: str) -> List[str]:
        t = _norm(text) if self.lowercase else text.strip()
        words = t.split()
        if self.strip_punct:
            words = [w.strip("".join(self._punct)) for w in words]
            words = [w for w in words if w]
        return words

    def spec(self) -> Dict[str, Any]:
        return {"name": self.name, "version": self.version,
                "lowercase": self.lowercase,
                "strip_punct": self.strip_punct,
                "note": "tokenize+normalize only — BoW vectorization "
                        "happens in language_processor at model time"}

    @staticmethod
    def spec_matches(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        """True if two preprocessing specs are identical — used to catch
        train/inference preprocessing drift."""
        return all(a.get(k) == b.get(k)
                   for k in ("name", "version", "lowercase",
                             "strip_punct"))


# ---------------------------------------------------------------------------
# Dataset validation & cleaning
# ---------------------------------------------------------------------------

@dataclass
class CleanReport:
    total: int = 0
    valid: int = 0
    invalid_schema: int = 0
    missing_label: int = 0
    empty_text: int = 0
    duplicates_removed: int = 0
    invalid_records: List[Dict[str, Any]] = field(default_factory=list)


def validate_and_clean(records: Iterable[Dict[str, Any]],
                       required_fields: tuple = ("text", "label"),
                       valid_labels: Optional[set] = None,
                       max_invalid_keep: int = 50
                       ) -> tuple:
    """Validate + dedup records. Returns (clean_records, CleanReport).

    Invalid records are counted and a bounded sample kept for the
    quality report — never silently dropped without a count.
    """
    rep = CleanReport()
    seen = set()
    clean = []
    for r in records:
        rep.total += 1
        missing = [f for f in required_fields
                   if not isinstance(r, dict) or f not in r]
        if missing:
            rep.invalid_schema += 1
            if len(rep.invalid_records) < max_invalid_keep:
                rep.invalid_records.append(
                    {"record": str(r)[:200], "missing": missing})
            continue
        label = r.get("label")
        if label is None or (isinstance(label, str) and not label.strip()):
            rep.missing_label += 1
            continue
        if valid_labels is not None and label not in valid_labels:
            rep.invalid_schema += 1
            if len(rep.invalid_records) < max_invalid_keep:
                rep.invalid_records.append(
                    {"record": str(r)[:200],
                     "error": f"label {label!r} not in valid set"})
            continue
        text = r.get("text")
        if not isinstance(text, str) or not text.strip():
            rep.empty_text += 1
            continue
        key = _norm(text)
        if key in seen:
            rep.duplicates_removed += 1
            continue
        seen.add(key)
        clean.append({"text": text, "label": label})
    rep.valid = len(clean)
    return clean, rep


# ---------------------------------------------------------------------------
# Deterministic split + leakage check
# ---------------------------------------------------------------------------

def split_records(records: List[Dict[str, Any]], seed: int = 0,
                  val_frac: float = 0.15, test_frac: float = 0.15
                  ) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministic seeded split. Same input+seed → identical split.
    Raises on empty resulting splits."""
    if not records:
        raise DataPipeError("cannot split empty dataset")
    n = len(records)
    if n < 10:
        raise DataPipeError(
            f"dataset too small for 3-way split ({n} < 10)")
    import random
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    test = [records[i] for i in idx[:n_test]]
    val = [records[i] for i in idx[n_test:n_test + n_val]]
    train = [records[i] for i in idx[n_test + n_val:]]
    if not train or not val or not test:
        raise DataPipeError("split produces empty partition")
    return {"train": train, "val": val, "test": test}


def leakage_check(splits: Dict[str, List[Dict[str, Any]]]
                  ) -> Dict[str, Any]:
    """Detect duplicate normalized text across splits — label leakage."""
    sets = {k: {_norm(r["text"]) for r in v}
            for k, v in splits.items()}
    leaks = {}
    keys = list(sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            inter = sets[a] & sets[b]
            if inter:
                leaks[f"{a}↔{b}"] = len(inter)
    return {"leakage_free": not leaks, "cross_split_duplicates": leaks}


# ---------------------------------------------------------------------------
# Quality report
# ---------------------------------------------------------------------------

def quality_report(records: List[Dict[str, Any]],
                   splits: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                   rep: Optional[CleanReport] = None) -> Dict[str, Any]:
    """Data-quality report: balance, missing, duplicates, invalid,
    suspicious correlations, split leakage."""
    from collections import Counter
    labels = Counter(r["label"] for r in records)
    n = len(records)
    balance = {k: round(v / n, 4) for k, v in labels.most_common()}
    # suspicious correlation: per-class mean text length — flags when a
    # trivial feature nearly separates classes
    by_class_len = {}
    for lab in labels:
        lens = [len(r["text"].split()) for r in records
                if r["label"] == lab]
        by_class_len[lab] = round(sum(lens) / len(lens), 2)
    lengths = list(by_class_len.values())
    suspicious = bool(lengths) and (max(lengths) - min(lengths) >
                                    0.8 * (sum(lengths) / len(lengths)))
    report = {
        "n_records": n,
        "n_classes": len(labels),
        "class_balance": balance,
        "missing_labels": rep.missing_label if rep else 0,
        "duplicates_removed": rep.duplicates_removed if rep else 0,
        "invalid_records": rep.invalid_schema if rep else 0,
        "empty_text": rep.empty_text if rep else 0,
        "mean_words_per_class": by_class_len,
        "suspicious_length_correlation": suspicious,
        "invalid_samples": (rep.invalid_records[:10] if rep else []),
    }
    if splits:
        report["split_leakage"] = leakage_check(splits)
        report["split_sizes"] = {k: len(v) for k, v in splits.items()}
    return report


# ---------------------------------------------------------------------------
# Versioned dataset store
# ---------------------------------------------------------------------------

class DatasetVersion:
    """A named, fingerprinted, privacy-tagged dataset version."""
    def __init__(self, name: str, version: str, records: List[Dict],
                 splits: Dict[str, List[Dict]], preprocessor: Preprocessor,
                 license_: str = "", privacy: str = "local",
                 report: Optional[Dict] = None):
        self.name = name
        self.version = version
        self.fingerprint = _fingerprint(records)
        self.counts = {k: len(v) for k, v in splits.items()}
        self.preprocessor_spec = preprocessor.spec()
        self.license = license_
        self.privacy = privacy
        self.report = report or {}
        self.created = __import__("time").strftime("%Y-%m-%dT%H:%M:%S")
        self._splits = splits
        self._records = records

    def split(self, which: str) -> List[Dict[str, Any]]:
        return self._splits[which]

    def all_records(self) -> List[Dict[str, Any]]:
        return self._records


class DatasetStore:
    """Persists dataset versions as JSON manifests under a directory.
    Actual record payloads stay with the caller — the store tracks
    identity, fingerprints, splits manifests, preprocessing spec,
    license/privacy, and supports deletion."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._versions: Dict[str, DatasetVersion] = {}
        self._load()

    def _path(self, name: str, version: str) -> Path:
        return self.root / f"{name}@{version}.json"

    def _load(self):
        for f in self.root.glob("*@*.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                # reconstruct lightweight version (records not stored)
                v = DatasetVersion.__new__(DatasetVersion)
                v.name, v.version = d["name"], d["version"]
                v.fingerprint = d["fingerprint"]
                v.counts = d["counts"]
                v.preprocessor_spec = d["preprocessor_spec"]
                v.license, v.privacy = d.get("license", ""), \
                    d.get("privacy", "local")
                v.report = d.get("report", {})
                v.created = d.get("created", "")
                v._splits, v._records = {}, []
                self._versions[f"{v.name}@{v.version}"] = v
            except Exception:
                continue   # corrupt manifest skipped, not fatal

    def save(self, dv: DatasetVersion):
        key = f"{dv.name}@{dv.version}"
        self._versions[key] = dv
        manifest = {
            "name": dv.name, "version": dv.version,
            "fingerprint": dv.fingerprint, "counts": dv.counts,
            "preprocessor_spec": dv.preprocessor_spec,
            "license": dv.license, "privacy": dv.privacy,
            "report": dv.report, "created": dv.created,
        }
        tmp = self._path(dv.name, dv.version).with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        import os
        os.replace(tmp, self._path(dv.name, dv.version))

    def get(self, name: str, version: str) -> Optional[DatasetVersion]:
        return self._versions.get(f"{name}@{version}")

    def delete(self, name: str, version: str) -> bool:
        """Delete a dataset version — removes manifest and in-memory
        records. Honors deletion requirements; returns True if removed."""
        key = f"{name}@{version}"
        p = self._path(name, version)
        existed = key in self._versions or p.exists()
        self._versions.pop(key, None)
        if p.exists():
            p.unlink()
        return existed

    def build(self, adapter, name: str, version: str,
              preprocessor: Optional[Preprocessor] = None,
              valid_labels: Optional[set] = None,
              license_: str = "", privacy: str = "local",
              seed: int = 0) -> DatasetVersion:
        """Full pipeline: adapt → validate/clean → split → report → store.
        Streaming adapters keep RAM bounded (records materialized once
        for splitting — documented; true out-of-core split is future
        work for very large sets)."""
        prep = preprocessor or Preprocessor()
        raw = list(adapter.iter_records())
        clean, rep = validate_and_clean(raw, valid_labels=valid_labels)
        if not clean:
            raise DataPipeError("no valid records after cleaning")
        splits = split_records(clean, seed=seed)
        # apply preprocessing to produce token lists for consumers
        for part in splits.values():
            for r in part:
                r["tokens"] = prep.transform(r["text"])
        report = quality_report(clean, splits, rep)
        dv = DatasetVersion(name, version, clean, splits, prep,
                            license_=license_, privacy=privacy,
                            report=report)
        self.save(dv)
        return dv
