"""Tests for brain/kg.py — knowledge graph."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import kg


def _kg(path=None):
    return kg.KnowledgeGraph(path=path)


class TestEntities(unittest.TestCase):
    def test_deterministic_id(self):
        g = _kg()
        e1 = g.add_entity("Alice", "person")
        e2 = g.add_entity("Alice", "person")
        self.assertEqual(e1.id, e2.id)
        self.assertEqual(len(g.entities), 1)

    def test_no_fuzzy_merge(self):
        g = _kg()
        apple = g.add_entity("Apple", "company")
        fruit = g.add_entity("Apple", "fruit")
        self.assertNotEqual(apple.id, fruit.id)
        self.assertEqual(len(g.entities), 2)

    def test_alias_resolves_same_entity(self):
        g = _kg()
        g.add_entity("International Business Machines", "org",
                     aliases=["IBM"])
        self.assertIsNotNone(g.resolve("ibm"))
        self.assertIsNotNone(g.resolve("IBM"))
        self.assertEqual(g.resolve("ibm").type, "org")

    def test_sources_merged_on_dedup(self):
        g = _kg()
        g.add_entity("Alice", "person", source="doc1")
        g.add_entity("Alice", "person", source="doc2")
        self.assertEqual(g.entities[list(g.entities)[0]].sources,
                         ["doc1", "doc2"])


class TestRelations(unittest.TestCase):
    def _setup(self):
        g = _kg()
        g.add_entity("Alice", "person", source="d1")
        g.add_entity("Acme", "org", source="d1")
        return g

    def test_add_relation(self):
        g = self._setup()
        r = g.add_relation("Alice", "Acme", "works_at",
                           source="d1")
        self.assertEqual(r.type, "works_at")
        self.assertEqual(r.kind, "explicit")

    def test_unknown_rel_type_rejected(self):
        g = self._setup()
        with self.assertRaises(kg.KGError):
            g.add_relation("Alice", "Acme", "bogus_rel")

    def test_missing_entity_rejected(self):
        g = self._setup()
        with self.assertRaises(kg.KGError):
            g.add_relation("Alice", "Ghost", "works_at")

    def test_inferred_marked(self):
        g = self._setup()
        r = g.add_relation("Alice", "Acme", "related_to",
                           kind="inferred", confidence=0.4)
        self.assertEqual(r.kind, "inferred")
        self.assertEqual(r.confidence, 0.4)


class TestTraversal(unittest.TestCase):
    def _chain(self):
        g = _kg()
        for n, t in [("A", "person"), ("B", "org"), ("C", "place"),
                     ("D", "concept")]:
            g.add_entity(n, t, source="d")
        g.add_relation("A", "B", "works_at")
        g.add_relation("B", "C", "located_in")
        g.add_relation("C", "D", "part_of")
        return g

    def test_neighbors(self):
        g = self._chain()
        e = g.resolve("A")
        n = g.neighbors(e.id)
        self.assertEqual(len(n), 1)
        self.assertEqual(n[0]["entity"]["name"], "B")
        self.assertEqual(n[0]["direction"], "out")

    def test_traverse_depth_bounded(self):
        g = self._chain()
        r = g.traverse("A", depth=1)
        self.assertLessEqual(r["n_nodes"], 2)   # A + B only
        r2 = g.traverse("A", depth=3)
        self.assertGreater(r2["n_nodes"], r["n_nodes"])

    def test_max_depth_cap(self):
        g = self._chain()
        r = g.traverse("A", depth=99)
        self.assertLessEqual(r["depth"], kg.MAX_DEPTH)

    def test_inferred_excluded_when_disabled(self):
        g = _kg()
        g.add_entity("A", "person"); g.add_entity("B", "org")
        g.add_relation("A", "B", "related_to", kind="inferred")
        r = g.traverse("A", include_inferred=False)
        self.assertEqual(r["n_nodes"], 1)   # only A
        r2 = g.traverse("A", include_inferred=True)
        self.assertEqual(r2["n_nodes"], 2)


class TestRemoval(unittest.TestCase):
    def test_remove_source_purges(self):
        g = _kg()
        g.add_entity("A", "person", source="doc1")
        g.add_entity("B", "org", source="doc2")
        g.add_relation("A", "B", "works_at", source="doc1")
        r = g.remove_source("doc1")
        self.assertEqual(r["entities_removed"], 1)   # A lost its only src
        self.assertEqual(r["relations_removed"], 1)
        self.assertIsNone(g.resolve("A"))
        self.assertIsNotNone(g.resolve("B"))

    def test_entity_with_other_sources_survives(self):
        g = _kg()
        g.add_entity("A", "person", source="doc1")
        g.add_entity("A", "person", source="doc2")
        g.remove_source("doc1")
        self.assertIsNotNone(g.resolve("A"))


class TestProvenance(unittest.TestCase):
    def test_provenance_shows_sources(self):
        g = _kg()
        g.add_entity("A", "person", source="doc1", aliases=["Al"])
        g.add_entity("B", "org", source="doc2")
        g.add_relation("A", "B", "works_at", kind="inferred",
                       confidence=0.5, source="doc1")
        p = g.provenance("A")
        self.assertTrue(p["found"])
        self.assertIn("doc1", p["entity"]["sources"])
        self.assertEqual(p["n_relations"], 1)
        self.assertIn("inferred", p["note"])

    def test_stats(self):
        g = _kg()
        g.add_entity("A", "person"); g.add_entity("B", "org")
        g.add_relation("A", "B", "works_at")
        g.add_relation("A", "B", "related_to", kind="inferred")
        s = g.stats()
        self.assertEqual(s["entities"], 2)
        self.assertEqual(s["relations"], 2)
        self.assertEqual(s["inferred_relations"], 1)


class TestPersistence(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "kg.json"
            g = kg.KnowledgeGraph(path=p)
            g.add_entity("A", "person", aliases=["Al"], source="d")
            g.add_entity("B", "org", source="d")
            g.add_relation("A", "B", "works_at", source="d")
            g2 = kg.KnowledgeGraph(path=p)
            self.assertIsNotNone(g2.resolve("al"))
            self.assertEqual(g2.stats()["relations"], 1)


if __name__ == "__main__":
    unittest.main()
