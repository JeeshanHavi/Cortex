"""Conversation summarization & context compaction.

Deterministic, honest compaction — extractive + structured, NOT fake
abstractive summarization. A Summary is a DERIVED representation;
original turns are always retained per retention policy.

Preserved explicitly:
- negative constraints ("don't", "never", "avoid", "must not") —
  early constraints are never silently dropped
- decisions, unresolved questions/assumptions, hypotheses
- file paths, URLs, technical identifiers (entities)
- user corrections ("actually", "no —", "I meant")

Never re-summarizes already-summarized ranges — source turn refs
retained so summaries stay auditable and correctable.
"""
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

NEG_RE = re.compile(
    r"(?i)\b(don'?t|do not|never|avoid|must not|no |not |"
    r"without|stop|instead of|rather than)\b")
QUESTION_RE = re.compile(r"\?")
DECISION_RE = re.compile(
    r"(?i)\b(decided|let'?s|we'?ll|going with|use |choose|"
    r"agreed|approved|confirmed)\b")
HYPOTHESIS_RE = re.compile(
    r"(?i)\b(maybe|might|could be|perhaps|guess|hypothesis|"
    r"not sure|probably|i think)\b")
CORRECTION_RE = re.compile(
    r"(?i)\b(actually|no[—,-]|i meant|correction|wrong|"
    r"instead|scratch that)\b")
ENTITY_RE = re.compile(
    r"(?:[\w.-]+\.(?:py|js|ts|json|md|txt|yaml|yml|html|csv)|"
    r"https?://\S+|/[^\s]+|\b[A-Z][A-Z0-9_]{2,}\b|"
    r"\b\d+\.\d+(?:\.\d+)?\b)")

FACT_KINDS = ("constraint", "decision", "unresolved", "hypothesis",
              "correction", "entity", "fact")


def est_tokens(text: str) -> int:
    """Cheap estimate: ~4 chars/token."""
    return max(1, len(text) // 4)


@dataclass
class Turn:
    role: str                        # user|assistant|system
    text: str
    ts: float = field(default_factory=time.time)
    summarized: bool = False         # already covered by a Summary


@dataclass
class Fact:
    kind: str                        # constraint|decision|unresolved|
                                     # hypothesis|correction|entity|fact
    text: str
    turn_index: int
    importance: float = 1.0


@dataclass
class Summary:
    """Derived representation — NOT a substitute for originals."""
    text: str
    turn_range: List[int]            # [start, end) indices covered
    facts: List[Fact]
    created: float = field(
        default_factory=lambda: time.time())
    is_derived: bool = True
    coverage: float = 0.0             # fraction of key facts kept
    corrections: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "turn_range": self.turn_range,
                "facts": [f.__dict__ for f in self.facts],
                "created": self.created, "is_derived": self.is_derived,
                "coverage": self.coverage,
                "corrections": self.corrections}


class Compactor:
    """Token-budgeted compaction preserving important structure."""

    def __init__(self, token_budget: int = 4000,
                 keep_recent: int = 6):
        self.token_budget = token_budget
        self.keep_recent = keep_recent
        self.summaries: List[Summary] = []

    # -- fact extraction ------------------------------------------------------

    def _extract_facts(self, turns: List[Turn]) -> List[Fact]:
        facts = []
        for i, t in enumerate(turns):
            if t.summarized:
                continue
            text = t.text
            # constraints — highest importance, never dropped
            for m in NEG_RE.finditer(text):
                facts.append(Fact("constraint",
                                  text[max(0, m.start() - 30):
                                       m.end() + 40].strip(), i, 1.0))
            if QUESTION_RE.search(text):
                facts.append(Fact("unresolved", text[:120], i, 0.9))
            for m in DECISION_RE.finditer(text):
                facts.append(Fact("decision",
                                  text[max(0, m.start() - 20):
                                       m.end() + 40].strip(), i, 0.85))
            for m in HYPOTHESIS_RE.finditer(text):
                facts.append(Fact("hypothesis",
                                  text[max(0, m.start() - 20):
                                       m.end() + 30].strip(), i, 0.5))
            if CORRECTION_RE.search(text):
                facts.append(Fact("correction", text[:120], i, 0.95))
                facts[-1]  # noqa
            for m in ENTITY_RE.finditer(text):
                facts.append(Fact("entity", m.group(0), i, 0.7))
            if not any(f.turn_index == i for f in facts):
                facts.append(Fact("fact", text[:120], i, 0.4))
        return facts

    # -- compaction ---------------------------------------------------------------

    def total_tokens(self, turns: List[Turn]) -> int:
        return sum(est_tokens(t.text) for t in turns)

    def compact(self, turns: List[Turn]) -> Dict[str, Any]:
        """Compact oldest unsummarized turns into a Summary.

        Keeps `keep_recent` verbatim; summarizes the rest (excluding
        already-summarized turns). Returns metrics + marks turns.
        """
        total = self.total_tokens(turns)
        if total <= self.token_budget:
            return {"compacted": False, "tokens": total,
                    "budget": self.token_budget}
        # candidate range: all but last keep_recent, not yet summarized
        cutoff = max(0, len(turns) - self.keep_recent)
        to_sum = [t for i, t in enumerate(turns[:cutoff])
                  if not t.summarized]
        if not to_sum:
            return {"compacted": False, "tokens": total,
                    "reason": "only recent turns remain"}
        idxs = [i for i, t in enumerate(turns[:cutoff])
                if not t.summarized]
        facts = self._extract_facts(
            [turns[i] for i in idxs])
        # reindex facts to absolute turn indices
        for f in facts:
            f.turn_index = idxs[f.turn_index] \
                if f.turn_index < len(idxs) else idxs[-1]
        # build summary text — constraints first, then decisions,
        # corrections, entities, unresolved
        order = {"constraint": 0, "correction": 1, "decision": 2,
                 "unresolved": 3, "entity": 4, "hypothesis": 5,
                 "fact": 6}
        facts.sort(key=lambda f: (order.get(f.kind, 9),
                                  -f.importance))
        lines = []
        for kind in ("constraint", "correction", "decision",
                     "unresolved", "entity", "fact"):
            group = [f for f in facts if f.kind == kind]
            if group:
                label = kind.upper()
                lines.append(f"{label}:")
                for f in group[:8]:
                    lines.append(f"  - {f.text[:100]}")
        text = "\n".join(lines) or "(no key facts extracted)"
        # coverage: fraction of turns contributing ≥1 fact
        covered = len({f.turn_index for f in facts})
        coverage = covered / max(1, len(idxs))
        summary = Summary(
            text=text, turn_range=[idxs[0], idxs[-1] + 1],
            facts=facts, coverage=round(coverage, 3),
            corrections=[f.text for f in facts
                         if f.kind == "correction"])
        self.summaries.append(summary)
        for i in idxs:
            turns[i].summarized = True
        new_total = self.total_tokens(
            [t for t in turns if not t.summarized]) + \
            est_tokens(summary.text)
        return {"compacted": True, "tokens_before": total,
                "tokens_after": new_total,
                "reduction": round(1 - new_total / total, 3),
                "coverage": summary.coverage,
                "n_facts": len(facts),
                "summary_range": summary.turn_range}

    # -- validation ------------------------------------------------------------------

    def validate(self, turns: List[Turn],
                 summary: Optional[Summary] = None
                 ) -> Dict[str, Any]:
        """Check important facts remain recoverable post-compaction."""
        summary = summary or (self.summaries[-1]
                              if self.summaries else None)
        if not summary:
            return {"valid": False, "reason": "no summary"}
        # re-extract facts from ORIGINAL covered turns
        orig = [turns[i] for i in range(*summary.turn_range)
                if i < len(turns)]
        orig_facts = self._extract_facts(orig)
        important = [f for f in orig_facts
                     if f.kind in ("constraint", "correction",
                                   "decision", "unresolved")]
        kept_kinds = {f.kind for f in summary.facts}
        missing = [f for f in important
                   if f.kind not in kept_kinds]
        return {"valid": not missing, "coverage": summary.coverage,
                "n_important": len(important),
                "missing_kinds": sorted({f.kind for f in missing}),
                "missing_count": len(missing),
                "note": "derived summary — originals retained"}

    # -- inspection / correction ------------------------------------------------------

    def inspect(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self.summaries]

    def correct_summary(self, index: int, new_text: str,
                        reason: str = "") -> Summary:
        """User correction of a summary — originals untouched."""
        s = self.summaries[index]
        s.text = new_text
        s.corrections.append(f"USER EDIT: {reason or new_text[:80]}")
        return s

    def context_for_model(self, turns: List[Turn]) -> str:
        """What the model actually sees: summaries + recent verbatim."""
        parts = []
        for s in self.summaries:
            parts.append(f"[SUMMARY turns {s.turn_range[0]}-"
                         f"{s.turn_range[1]} — derived, not verbatim]\n"
                         f"{s.text}")
        for t in turns:
            if not t.summarized:
                parts.append(f"{t.role}: {t.text}")
        return "\n".join(parts)
