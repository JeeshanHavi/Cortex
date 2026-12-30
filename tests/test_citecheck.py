"""Tests for brain/citecheck.py — citation verification."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import citecheck as cc


def _evidence():
    return {
        "doc1": "The mitochondria produces ATP through oxidative "
                "phosphorylation in the inner membrane.",
        "doc2": "Python list comprehensions provide a concise way "
                "to create lists from iterables.",
    }


class TestVerdicts(unittest.TestCase):
    def test_direct_quote_verified(self):
        ck = cc.CitationChecker()
        claim = cc.Claim(
            "The mitochondria produces ATP through oxidative "
            "phosphorylation in the inner membrane",
            citations=["doc1"], claim_type="quote")
        r = ck.verify([claim], _evidence())
        v = r["verdicts"][0]
        self.assertEqual(v["verdict"], "verified")
        self.assertEqual(v["matched_doc"], "doc1")
        self.assertTrue(r["ok"])

    def test_paraphrase_accepted_by_default(self):
        ck = cc.CitationChecker()
        claim = cc.Claim(
            "Mitochondria generate ATP via oxidative phosphorylation",
            citations=["doc1"])
        r = ck.verify([claim], _evidence())
        self.assertIn(r["verdicts"][0]["verdict"],
                      ("paraphrase_ok", "verified"))

    def test_fabricated_doc_id(self):
        ck = cc.CitationChecker()
        claim = cc.Claim("Some claim", citations=["ghost_doc"])
        r = ck.verify([claim], _evidence())
        self.assertEqual(r["verdicts"][0]["verdict"], "fabricated")
        self.assertFalse(r["ok"])
        self.assertTrue(r["unresolved"])

    def test_stale_registered_not_retrieved(self):
        ck = cc.CitationChecker()
        ck.register_source(cc.SourceRecord("old_doc", version="1"))
        claim = cc.Claim("claim", citations=["old_doc"])
        r = ck.verify([claim], _evidence())
        self.assertEqual(r["verdicts"][0]["verdict"], "stale")

    def test_malformed_no_citations(self):
        ck = cc.CitationChecker()
        claim = cc.Claim("bare claim", citations=[])
        r = ck.verify([claim], _evidence())
        self.assertEqual(r["verdicts"][0]["verdict"], "malformed")

    def test_unsupported_low_overlap(self):
        ck = cc.CitationChecker()
        claim = cc.Claim(
            "Quantum chromodynamics governs quark confinement",
            citations=["doc1"])
        r = ck.verify([claim], _evidence())
        self.assertEqual(r["verdicts"][0]["verdict"], "unsupported")

    def test_direct_quote_policy_rejects_paraphrase(self):
        ck = cc.CitationChecker()
        pol = cc.EvidencePolicy(task_type="code",
                                require_direct_quotes=True)
        claim = cc.Claim(
            "Mitochondria make ATP through phosphorylation",
            citations=["doc1"])
        r = ck.verify([claim], _evidence(), policy=pol)
        self.assertEqual(r["verdicts"][0]["verdict"], "interpretation")

    def test_min_evidence_policy(self):
        ck = cc.CitationChecker()
        pol = cc.EvidencePolicy(task_type="medical", min_evidence=3)
        claim = cc.Claim(
            "The mitochondria produces ATP through oxidative "
            "phosphorylation in the inner membrane",
            citations=["doc1"])
        r = ck.verify([claim], _evidence(), policy=pol)
        # only 1 verified < min_evidence 3 → not ok
        self.assertFalse(r["ok"])

    def test_no_confidence_field(self):
        ck = cc.CitationChecker()
        claim = cc.Claim(
            "The mitochondria produces ATP through oxidative "
            "phosphorylation in the inner membrane",
            citations=["doc1"])
        r = ck.verify([claim], _evidence())
        # verdicts have no confidence/probability — separate concern
        for v in r["verdicts"]:
            self.assertNotIn("confidence", v)
            self.assertNotIn("probability", v)


class TestExtractClaims(unittest.TestCase):
    def test_sentence_split(self):
        claims = cc.extract_claims(
            "Mitochondria make ATP. They have inner membranes. Done.")
        self.assertEqual(len(claims), 3)

    def test_citation_map(self):
        claims = cc.extract_claims(
            "Mitochondria produce ATP energy.",
            citation_map={"mitochondria": ["doc1"]})
        self.assertEqual(claims[0].citations, ["doc1"])

    def test_no_map_all_unsupported(self):
        claims = cc.extract_claims("A claim without citations.")
        self.assertEqual(claims[0].citations, [])
        self.assertEqual(claims[0].claim_type, "unsupported")


class TestMultipleDocs(unittest.TestCase):
    def test_best_match_wins(self):
        ck = cc.CitationChecker()
        claim = cc.Claim(
            "Python list comprehensions provide concise list creation",
            citations=["doc1", "doc2"])
        r = ck.verify([claim], _evidence())
        v = r["verdicts"][0]
        self.assertEqual(v["matched_doc"], "doc2")


if __name__ == "__main__":
    unittest.main()
