"""Knowledge graph — entities & typed relationships.

Optional structured layer over document retrieval. Deterministic IDs,
explicit alias handling (NO fuzzy name merging — "Apple" company vs
fruit stay distinct unless alias declared), typed relations with
confidence + provenance, inferred relations never treated as verified.

Bounds: traversal limited by depth + max_nodes; expansion optional —
plain doc retrieval remains the default for tasks that don't need it.
"""
import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

REL_TYPES = {
    "works_at", "located_in", "part_of", "uses", "created_by",
    "depends_on", "mentions", "owns", "authored", "related_to",
    "supersedes", "contradicts",
}
MAX_DEPTH = 3
MAX_NODES = 50


class KGError(Exception):
    pass


def entity_id(entity_type: str, name: str) -> str:
    """Deterministic ID — same type+canonical name → same ID.
    Different types/names → different IDs (no fuzzy merge)."""
    canon = f"{entity_type}|{name.strip().lower()}"
    return "e_" + hashlib.sha256(canon.encode()).hexdigest()[:12]


@dataclass
class Entity:
    id: str
    name: str
    type: str                       # person|org|place|concept|file|...
    aliases: List[str] = field(default_factory=list)
    owner: str = "user"
    workspace: str = "default"
    sources: List[str] = field(default_factory=list)   # doc_ids
    confidence_basis: str = "explicit"   # explicit|alias|inferred
    created: float = field(
        default_factory=lambda: time.time())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Entity":
        return Entity(**{k: v for k, v in d.items()
                         if k in Entity.__dataclass_fields__})


@dataclass
class Relation:
    src: str                        # entity id
    dst: str
    type: str                       # must be in REL_TYPES
    kind: str = "explicit"          # explicit|inferred
    confidence: float = 1.0
    source: str = ""                # doc_id / provider ref
    created: float = field(
        default_factory=lambda: time.time())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Relation":
        return Relation(**{k: v for k, v in d.items()
                           if k in Relation.__dataclass_fields__})


class KnowledgeGraph:
    """Entity/relationship store with provenance + bounded traversal."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Relation] = []
        self._alias_index: Dict[str, str] = {}   # alias -> entity id
        self._load()

    # -- persistence -------------------------------------------------------------

    def _load(self):
        if self.path and self.path.exists():
            try:
                d = json.loads(self.path.read_text("utf-8"))
                self.entities = {k: Entity.from_dict(v)
                                 for k, v in d.get("entities", {}).items()}
                self.relations = [Relation.from_dict(r)
                                  for r in d.get("relations", [])]
                for e in self.entities.values():
                    for a in e.aliases:
                        self._alias_index[a.lower()] = e.id
            except Exception:
                pass

    def _save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "entities": {k: e.to_dict() for k, e in
                         self.entities.items()},
            "relations": [r.to_dict() for r in self.relations]},
            indent=2), encoding="utf-8")

    # -- entities --------------------------------------------------------------------

    def add_entity(self, name: str, type: str, aliases: Optional[List] = None,
                   owner: str = "user", workspace: str = "default",
                   source: str = "", confidence_basis: str = "explicit"
                   ) -> Entity:
        """Deterministic dedup: same type+name → same entity (sources
        merged). Aliases resolve to the SAME entity only when declared
        — similar names NEVER auto-merge."""
        eid = entity_id(type, name)
        if eid in self.entities:
            e = self.entities[eid]
            if source and source not in e.sources:
                e.sources.append(source)
            for a in (aliases or []):
                if a.lower() not in self._alias_index:
                    e.aliases.append(a)
                    self._alias_index[a.lower()] = eid
            self._save()
            return e
        e = Entity(id=eid, name=name, type=type,
                   aliases=list(aliases or []), owner=owner,
                   workspace=workspace,
                   sources=[source] if source else [],
                   confidence_basis=confidence_basis)
        self.entities[eid] = e
        for a in e.aliases:
            self._alias_index[a.lower()] = eid
        self._save()
        return e

    def resolve(self, name: str, type: Optional[str] = None
                ) -> Optional[Entity]:
        """Lookup by canonical name or declared alias — exact match
        only, no fuzzy similarity."""
        # alias first (explicitly declared)
        if name.lower() in self._alias_index:
            e = self.entities.get(self._alias_index[name.lower()])
            if e and (type is None or e.type == type):
                return e
        for e in self.entities.values():
            if e.name.lower() == name.lower() and \
                    (type is None or e.type == type):
                return e
        return None

    # -- relations ---------------------------------------------------------------------

    def add_relation(self, src_name: str, dst_name: str, rel_type: str,
                     src_type: Optional[str] = None,
                     dst_type: Optional[str] = None,
                     kind: str = "explicit", confidence: float = 1.0,
                     source: str = "") -> Relation:
        """Validated relation — entities must exist (auto-created as
        'concept' stubs? NO — require explicit entities to avoid
        phantom nodes)."""
        if rel_type not in REL_TYPES:
            raise KGError(f"unknown relation type '{rel_type}' — "
                          f"allowed: {sorted(REL_TYPES)}")
        if kind not in ("explicit", "inferred"):
            raise KGError(f"bad kind '{kind}'")
        src = self.resolve(src_name, src_type)
        dst = self.resolve(dst_name, dst_type)
        if not src or not dst:
            missing = src_name if not src else dst_name
            raise KGError(f"entity '{missing}' not found — "
                          f"add_entity first")
        rel = Relation(src=src.id, dst=dst.id, type=rel_type, kind=kind,
                       confidence=confidence, source=source)
        self.relations.append(rel)
        self._save()
        return rel

    # -- removal ----------------------------------------------------------------------------

    def remove_source(self, source: str) -> Dict[str, int]:
        """Purge all entities/relations whose ONLY provenance is the
        removed source; relations referencing removed entities go too."""
        removed_e = removed_r = 0
        dead = set()
        for eid, e in list(self.entities.items()):
            e.sources = [s for s in e.sources if s != source]
            if not e.sources:
                dead.add(eid)
                del self.entities[eid]
                removed_e += 1
        before = len(self.relations)
        self.relations = [r for r in self.relations
                          if r.src not in dead and r.dst not in dead
                          and r.source != source]
        removed_r = before - len(self.relations)
        self._rebuild_alias()
        self._save()
        return {"entities_removed": removed_e,
                "relations_removed": removed_r}

    def _rebuild_alias(self):
        self._alias_index = {}
        for e in self.entities.values():
            for a in e.aliases:
                self._alias_index[a.lower()] = e.id

    # -- traversal ------------------------------------------------------------------------------

    def neighbors(self, entity_id_: str, rel_type: Optional[str] = None,
                  direction: str = "both") -> List[Dict[str, Any]]:
        out = []
        for r in self.relations:
            if rel_type and r.type != rel_type:
                continue
            if direction in ("out", "both") and r.src == entity_id_:
                e = self.entities.get(r.dst)
                if e:
                    out.append({"entity": e.to_dict(), "rel": r.type,
                                "rel_kind": r.kind,
                                "direction": "out",
                                "confidence": r.confidence})
            if direction in ("in", "both") and r.dst == entity_id_:
                e = self.entities.get(r.src)
                if e:
                    out.append({"entity": e.to_dict(), "rel": r.type,
                                "rel_kind": r.kind,
                                "direction": "in",
                                "confidence": r.confidence})
        return out

    def traverse(self, start_name: str, depth: int = 1,
                 max_nodes: int = MAX_NODES,
                 rel_type: Optional[str] = None,
                 include_inferred: bool = True) -> Dict[str, Any]:
        """Bounded BFS — depth ≤ MAX_DEPTH, nodes ≤ max_nodes.
        Inferred relations excluded unless include_inferred."""
        start = self.resolve(start_name)
        if not start:
            return {"nodes": [], "edges": [], "truncated": False,
                    "reason": "entity not found"}
        depth = min(depth, MAX_DEPTH)
        visited: Set[str] = {start.id}
        frontier = [start.id]
        edges = []
        truncated = False
        for _ in range(depth):
            nxt = []
            for eid in frontier:
                for r in self.relations:
                    if rel_type and r.type != rel_type:
                        continue
                    if not include_inferred and r.kind == "inferred":
                        continue
                    other = None
                    if r.src == eid:
                        other = r.dst
                    elif r.dst == eid:
                        other = r.src
                    if other and other not in visited:
                        if len(visited) >= max_nodes:
                            truncated = True
                            break
                        visited.add(other)
                        nxt.append(other)
                        edges.append({"src": r.src, "dst": r.dst,
                                      "type": r.type,
                                      "kind": r.kind})
                if truncated:
                    break
            frontier = nxt
            if not frontier or truncated:
                break
        nodes = [self.entities[i].to_dict() for i in visited
                 if i in self.entities]
        return {"nodes": nodes, "edges": edges,
                "truncated": truncated, "depth": depth,
                "n_nodes": len(nodes)}

    # -- provenance ---------------------------------------------------------------------------

    def provenance(self, entity_name: str) -> Dict[str, Any]:
        """Why does this entity exist — sources, aliases, relations."""
        e = self.resolve(entity_name)
        if not e:
            return {"found": False}
        rels = [r.to_dict() for r in self.relations
                if r.src == e.id or r.dst == e.id]
        return {"found": True, "entity": e.to_dict(),
                "relations": rels,
                "n_relations": len(rels),
                "note": "inferred relations are hypotheses, not "
                        "verified facts"}

    def stats(self) -> Dict[str, int]:
        return {"entities": len(self.entities),
                "relations": len(self.relations),
                "inferred_relations":
                    sum(1 for r in self.relations
                        if r.kind == "inferred")}
