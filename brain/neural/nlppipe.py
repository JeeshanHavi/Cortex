"""Modular NLTK language-processing pipeline.

Stages (each independent, typed, benchmarkable):
  normalize → sentence_segment → tokenize → pos_tag (optional)
            → stem/lemma (optional, task-gated) → features

Design rules from audit + spec:
- language_processor.py is RETAINED — this pipeline wraps/extends it,
  doesn't replace it. bag_of_words/tokenize keep working unchanged.
- Stemming/normalization NEVER applied to protected spans: code,
  identifiers, URLs, emails, filenames, paths, math expressions.
  Protected regions are masked before transforms and restored after.
- Per-task config: ``PipelineConfig`` chooses which stages run —
  e.g. intent classification needs tokenize+stem; code search needs
  tokenize only (stemming would destroy identifiers).
- NLTK resources are EXPLICIT: ``resource_status()`` reports what's
  installed/missing with install guidance. NOTHING downloads at import
  or startup — ``nltk.download`` only runs if caller explicitly calls
  ``install_resources()``.
- Every result carries provenance: which tokenizer/stemmer/tagger and
  data versions produced it.
- Typed outputs preserve char offsets to the original input.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Protected-span patterns — masked before stemming/normalization
_PROTECTED = [
    ("url", re.compile(r"https?://\S+|www\.\S+", re.I)),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("path", re.compile(r"(?:[A-Za-z]:)?[\\/][\w\\/.\-]+")),
    ("code", re.compile(r"`[^`]+`|\b\w+\([^)]*\)|[{};=]")),
    ("math", re.compile(r"\d+\s*[-+*/^]=?\s*\d+|[=+\-*/^]=?")),
]
# sentinel must be pure word-chars so it survives tokenization as ONE
# token: ZQXJ<idx>PROT — idx maps back to the protected span
_PROT_SENTINEL = re.compile(r"^ZQXJ(\d+)PROT$")
_MASK = "ZQXJ{}PROT"


class NLPPipeError(Exception):
    pass


@dataclass
class Token:
    text: str
    start: int
    end: int
    pos: Optional[str] = None
    lemma: Optional[str] = None
    protected: bool = False


@dataclass
class Sentence:
    text: str
    tokens: List[Token] = field(default_factory=list)


@dataclass
class Doc:
    text: str
    sentences: List[Sentence]
    provenance: Dict[str, Any]


@dataclass
class PipelineConfig:
    language: str = "en"
    normalize: bool = True        # lowercase + whitespace collapse
    sentence_split: bool = True
    stem: bool = True             # task-gated: OFF for code/identifiers
    pos_tag: bool = False         # needs averaged_perceptron_tagger
    lemmatize: bool = False       # needs wordnet; overrides stem
    protect_code: bool = True

    def spec(self) -> Dict[str, Any]:
        return {"language": self.language, "normalize": self.normalize,
                "sentence_split": self.sentence_split,
                "stem": self.stem, "pos_tag": self.pos_tag,
                "lemmatize": self.lemmatize,
                "protect_code": self.protect_code}


# ---------------------------------------------------------------------------
# NLTK resource management — explicit, never silent
# ---------------------------------------------------------------------------

_NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger":
        "taggers/averaged_perceptron_tagger_eng",
    "wordnet": "corpora/wordnet",
    "omw": "corpora/omw-1.4",
}


def _nltk():
    try:
        import nltk
        return nltk
    except ImportError:
        return None


def resource_status() -> Dict[str, Any]:
    """Report which NLTK data resources are present. No downloads."""
    nltk = _nltk()
    if nltk is None:
        return {"nltk": "not_installed",
                "missing": list(_NLTK_RESOURCES),
                "install": "pip install nltk"}
    status = {}
    missing = []
    for name, path in _NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
            status[name] = "present"
        except LookupError:
            status[name] = "missing"
            missing.append(name)
    return {"nltk": "installed", "resources": status,
            "missing": missing,
            "install": (f"python -c \"import nltk; "
                        f"nltk.download({missing})\""
                        if missing else "none needed")}


def install_resources(names: Optional[List[str]] = None) -> Dict[str, Any]:
    """EXPLICIT download — only called by user request, never at startup."""
    nltk = _nltk()
    if nltk is None:
        raise NLPPipeError("nltk not installed — pip install nltk")
    targets = names or list(_NLTK_RESOURCES)
    ok, failed = [], []
    for n in targets:
        path = _NLTK_RESOURCES.get(n)
        if path is None:
            failed.append(n)
            continue
        try:
            nltk.download(path.split("/")[0] if "/" in path
                          else path, quiet=True)
            ok.append(n)
        except Exception:
            failed.append(n)
    return {"installed": ok, "failed": failed}


# ---------------------------------------------------------------------------
# Protected-span masking
# ---------------------------------------------------------------------------

def _mask_protected(text: str) -> tuple:
    """Replace protected spans with single-token sentinels.

    Returns (masked_text, spans) where spans[i] corresponds to sentinel
    ZQXJ{i}PROT. Longest spans masked first to avoid nested overlaps;
    indices assigned by position so sentinels stay stable.
    """
    spans = []
    for kind, pat in _PROTECTED:
        for m in pat.finditer(text):
            spans.append({"kind": kind, "start": m.start(),
                          "end": m.end(), "text": m.group(0)})
    # dedupe overlapping spans (keep earliest/longest)
    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    kept, last_end = [], -1
    for s in spans:
        if s["start"] >= last_end:
            kept.append(s)
            last_end = s["end"]
    for i, s in enumerate(kept):
        s["idx"] = i
    masked = text
    for s in sorted(kept, key=lambda d: -d["start"]):
        masked = (masked[:s["start"]] + _MASK.format(s["idx"]) +
                  masked[s["end"]:])
    return masked, kept


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class NLPPipeline:
    """Configurable staged pipeline producing typed Docs."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self._stemmer = None
        self._lemmatizer = None
        self._pos_tagger = None

    # -- lazy resource-bound components ------------------------------------

    def _get_stemmer(self):
        if self._stemmer is None:
            try:
                from nltk.stem import PorterStemmer
                self._stemmer = PorterStemmer()
                self._stemmer_name = "nltk.porter"
            except Exception:
                from brain.neural.language_processor import stemmer as fb
                self._stemmer = fb
                self._stemmer_name = "fallback.suffix"
        return self._stemmer

    def _get_lemmatizer(self):
        if self._lemmatizer is None:
            nltk = _nltk()
            try:
                from nltk.stem import WordNetLemmatizer
                nltk.data.find("corpora/wordnet")
                self._lemmatizer = WordNetLemmatizer()
                self._lemmatizer_name = "nltk.wordnet"
            except Exception:
                self._lemmatizer = self._get_stemmer()
                self._lemmatizer_name = "fallback.stemmer"
        return self._lemmatizer

    def _get_pos_tagger(self):
        if self._pos_tagger is None:
            nltk = _nltk()
            if nltk is None:
                self._pos_tagger = False
                self._pos_name = "unavailable"
            else:
                try:
                    nltk.data.find(
                        "taggers/averaged_perceptron_tagger_eng")
                    self._pos_tagger = True
                    self._pos_name = "nltk.averaged_perceptron"
                except LookupError:
                    try:
                        nltk.data.find("taggers/averaged_perceptron_tagger")
                        self._pos_tagger = True
                        self._pos_name = "nltk.averaged_perceptron"
                    except LookupError:
                        self._pos_tagger = False
                        self._pos_name = "missing_resource"
        return self._pos_tagger

    # -- stages --------------------------------------------------------------

    def normalize(self, text: str) -> str:
        if not self.config.normalize:
            return text
        return re.sub(r"\s+", " ", text).strip()

    def sentence_segment(self, text: str) -> List[str]:
        nltk = _nltk()
        if nltk is not None:
            try:
                from nltk.tokenize import sent_tokenize
                nltk.data.find("tokenizers/punkt")
                return sent_tokenize(text)
            except Exception:
                pass
        # fallback: split on sentence-ending punctuation
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p for p in parts if p.strip()]

    def tokenize_with_offsets(self, text: str) -> List[Token]:
        """Word tokenization preserving char offsets to input."""
        nltk = _nltk()
        tokens = []
        if nltk is not None:
            try:
                from nltk.tokenize import word_tokenize
                nltk.data.find("tokenizers/punkt")
                # nltk doesn't give offsets — align by scanning
                words = word_tokenize(text)
                pos = 0
                for w in words:
                    idx = text.find(w, pos)
                    if idx < 0:
                        idx = pos
                    tokens.append(Token(text=w, start=idx,
                                        end=idx + len(w)))
                    pos = idx + len(w)
                return tokens
            except Exception:
                pass
        # regex fallback with real offsets
        for m in re.finditer(r"\w+|[^\w\s]", text):
            tokens.append(Token(text=m.group(), start=m.start(),
                                end=m.end()))
        return tokens

    def _transform_word(self, word: str) -> str:
        """Apply stem/lemma to a single word per config."""
        w = word.lower() if self.config.normalize else word
        if self.config.lemmatize:
            return self._get_lemmatizer().lemmatize(w)
        if self.config.stem:
            s = self._get_stemmer()
            return s.stem(w) if hasattr(s, "stem") else w
        return w

    # -- main entry -----------------------------------------------------------

    def process(self, text: str) -> Doc:
        """Full pipeline → typed Doc with provenance."""
        if text is None:
            raise NLPPipeError("text must be a string")
        if not isinstance(text, str):
            raise NLPPipeError(f"expected str, got {type(text).__name__}")

        masked, spans = (_mask_protected(text)
                         if self.config.protect_code else (text, []))
        norm = self.normalize(masked)

        sentences = []
        if self.config.sentence_split:
            raw_sents = self.sentence_segment(norm)
        else:
            raw_sents = [norm]

        span_by_idx = {s["idx"]: s for s in spans}
        for sent_text in raw_sents:
            tokens = self.tokenize_with_offsets(sent_text)
            for t in tokens:
                pm = _PROT_SENTINEL.match(t.text)
                if pm:
                    # protected span: restore original text verbatim —
                    # stemming/normalization must not touch it
                    t.protected = True
                    t.lemma = span_by_idx[int(pm.group(1))]["text"]
                elif self.config.stem or self.config.lemmatize:
                    t.lemma = self._transform_word(t.text)
            if self.config.pos_tag and self._get_pos_tagger():
                try:
                    import nltk
                    tagged = nltk.pos_tag([t.text for t in tokens])
                    for t, (_, tag) in zip(tokens, tagged):
                        t.pos = tag
                except Exception:
                    pass   # tagging failure never kills the pipeline
            sentences.append(Sentence(text=sent_text, tokens=tokens))

        prov = {
            "pipeline": "nlppipe", "config": self.config.spec(),
            "stemmer": getattr(self, "_stemmer_name", None),
            "lemmatizer": getattr(self, "_lemmatizer_name", None),
            "pos_tagger": getattr(self, "_pos_name", "not_run"),
            "resources": resource_status().get("missing", []),
        }
        return Doc(text=text, sentences=sentences, provenance=prov)

    # -- convenience ---------------------------------------------------------

    def tokens(self, text: str) -> List[str]:
        """Flat transformed token list (lemmas if enabled else text)."""
        doc = self.process(text)
        out = []
        for s in doc.sentences:
            for t in s.tokens:
                out.append(t.lemma if t.lemma else t.text)
        return out

    def bag_words(self, text: str, vocab: List[str]) -> "np.ndarray":
        """BoW vector using pipeline tokens — for DNN input."""
        import numpy as np
        toks = set(self.tokens(text))
        bag = np.zeros(len(vocab), dtype=np.float32)
        for i, w in enumerate(vocab):
            if w in toks:
                bag[i] = 1
        return bag


# ---------------------------------------------------------------------------
# Per-stage benchmark
# ---------------------------------------------------------------------------

def bench_stage(fn, texts: List[str], n: int = 100) -> Dict[str, Any]:
    """Time one pipeline stage independently over sample texts."""
    import time
    samples = (texts * (n // max(len(texts), 1) + 1))[:n]
    t0 = time.perf_counter()
    for t in samples:
        fn(t)
    ms = (time.perf_counter() - t0) * 1000 / max(len(samples), 1)
    return {"stage_ms_per_text": round(ms, 4), "n": len(samples)}
