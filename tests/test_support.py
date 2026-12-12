"""Tests for core/support.py — diagnostics & support bundles."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from core import support as sup


class TestRedaction(unittest.TestCase):
    def test_redact_obj_scrubs_keys(self):
        obj = {"api_key": "sk-123", "nested": {"password": "pw"},
               "safe": "hello"}
        out = sup._redact_obj(obj)
        self.assertEqual(out["api_key"], "***REDACTED***")
        self.assertEqual(out["nested"]["password"], "***REDACTED***")
        self.assertEqual(out["safe"], "hello")

    def test_redact_obj_strings_via_securelog(self):
        out = sup._redact_obj("token=abc123secret")
        self.assertNotIn("abc123secret", str(out))


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "DataBase").mkdir()
        (self.dir / "DataBase" / "config.json").write_text(
            '{"a": 1}', encoding="utf-8")
        (self.dir / "DataBase" / "bad.json").write_text(
            "{oops", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _diag(self, **kw):
        return sup.SupportDiagnostics(
            app_dir=self.dir,
            config_paths=[self.dir / "DataBase" / "config.json",
                          self.dir / "DataBase" / "bad.json"],
            **kw)

    def test_config_bad_json_fails(self):
        d = self._diag().check_config()
        self.assertEqual(d["status"], "fail")
        self.assertIn("bad.json", d["detail"])

    def test_config_all_good(self):
        d = sup.SupportDiagnostics(
            app_dir=self.dir,
            config_paths=[self.dir / "DataBase" / "config.json"]
        ).check_config()
        self.assertEqual(d["status"], "ok")

    def test_config_missing_unavailable(self):
        d = sup.SupportDiagnostics(
            app_dir=self.dir,
            config_paths=[self.dir / "nope.json"]).check_config()
        self.assertEqual(d["status"], "unavailable")

    def test_storage_check(self):
        d = self._diag().check_storage()
        self.assertIn(d["status"], ("ok", "warn"))
        self.assertIn("GB free", d["detail"])

    def test_runtime_check(self):
        d = self._diag().check_runtime()
        self.assertEqual(d["status"], "ok")

    def test_run_all_shape(self):
        d = self._diag(probe_fns={
            "network": lambda: {"check": "network",
                                "status": "ok", "detail": "mock"}})
        res = d.run_all(only=["network", "storage", "nonexistent"])
        self.assertEqual(res["checks"]["network"]["status"], "ok")
        self.assertEqual(res["checks"]["nonexistent"]["status"],
                         "unavailable")
        self.assertIn("failing", res)

    def test_probe_exception_captured(self):
        def boom():
            raise RuntimeError("x")
        d = self._diag(probe_fns={"network": boom})
        res = d.run_all(only=["network"])
        self.assertEqual(res["checks"]["network"]["status"], "error")


class TestBundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "DataBase").mkdir()
        (self.dir / "DataBase" / "config.json").write_text(
            json.dumps({"api_key": "sk-secret", "theme": "dark"}),
            encoding="utf-8")
        (self.dir / "logs").mkdir()
        (self.dir / "logs" / "operational.jsonl").write_text(
            '{"msg": "token=abc123 ran fine"}\n', encoding="utf-8")
        self.diag = sup.SupportDiagnostics(
            app_dir=self.dir,
            config_paths=[self.dir / "DataBase" / "config.json"])
        self.bundle = sup.SupportBundle(self.diag, app_dir=self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_requires_approval(self):
        res = self.bundle.build(self.dir / "b.zip", approved=False)
        self.assertFalse(res["exported"])

    def test_build_zip_with_manifest(self):
        out = self.dir / "b.zip"
        res = self.bundle.build(out)
        self.assertTrue(res["exported"])
        with zipfile.ZipFile(out) as z:
            names = z.namelist()
            self.assertIn("manifest.json", names)
            self.assertIn("versions.json", names)
            self.assertIn("diagnostics.json", names)
            man = json.loads(z.read("manifest.json"))
            self.assertIn("files", man)
            for fname, meta in man["files"].items():
                if fname != "diagnostics.json":
                    self.assertIn("sha256", meta)

    def test_config_secrets_redacted_in_bundle(self):
        out = self.dir / "b.zip"
        self.bundle.build(out)
        with zipfile.ZipFile(out) as z:
            cfg = z.read("config_redacted.json").decode()
            self.assertNotIn("sk-secret", cfg)
            self.assertIn("***REDACTED***", cfg)
            self.assertIn("dark", cfg)

    def test_logs_redacted(self):
        out = self.dir / "b.zip"
        self.bundle.build(out)
        with zipfile.ZipFile(out) as z:
            logs = z.read("logs_redacted.txt").decode()
            self.assertNotIn("abc123", logs)

    def test_opt_in_sections_excluded_by_default(self):
        res = self.bundle.build(self.dir / "b.zip")
        self.assertNotIn("conversations", res["sections"])
        # explicitly request an opt-in section — no provider → skipped
        res2 = self.bundle.build(self.dir / "b2.zip",
                                 include=["conversations"])
        self.assertEqual(res2["sections"]["conversations"], "skipped")

    def test_preview_shows_sections(self):
        pv = self.bundle.preview()
        self.assertIn("versions", pv["sections"])
        self.assertTrue(pv["sections"]["versions"]["included"])
        self.assertFalse(pv["sections"]["conversations"]["included"])
        self.assertIn("secrets", pv["note"])

    def test_checksum_matches_content(self):
        import hashlib
        out = self.dir / "b.zip"
        self.bundle.build(out)
        with zipfile.ZipFile(out) as z:
            man = json.loads(z.read("manifest.json"))
            data = z.read("versions.json")
            self.assertEqual(
                hashlib.sha256(data).hexdigest(),
                man["files"]["versions.json"]["sha256"])

    def test_oversized_section_truncated(self):
        big = self.dir / "logs" / "big.jsonl"
        big.write_text('{"x": "' + "y" * (25 * 1024 * 1024) + '"}\n',
                       encoding="utf-8")
        out = self.dir / "big.zip"
        res = self.bundle.build(out)
        self.assertTrue(res["exported"])
        self.assertLess(Path(out).stat().st_size,
                        30 * 1024 * 1024)


class TestExplainer(unittest.TestCase):
    def test_symptom_matching(self):
        ex = sup.FailureExplainer()
        r = ex.explain("model fails to load")
        self.assertTrue(r["explanations"])
        self.assertIn("confidence", r["explanations"][0])

    def test_config_verified_when_check_fails(self):
        diag = {"checks": {"config": {"status": "fail"}}}
        ex = sup.FailureExplainer()
        r = ex.explain("config error", diagnostics=diag)
        verified = [e for e in r["explanations"] if e.get("verified")]
        self.assertTrue(verified)
        self.assertEqual(verified[0]["confidence"], "confirmed")

    def test_unverified_is_labeled_guess(self):
        ex = sup.FailureExplainer()
        r = ex.explain("backend problem")
        for e in r["explanations"]:
            self.assertFalse(e.get("verified", False))
        self.assertIn("hypotheses", r["note"])

    def test_no_match(self):
        ex = sup.FailureExplainer()
        r = ex.explain("quantum flux capacitor")
        self.assertEqual(r["explanations"][0]["confidence"], "none")


if __name__ == "__main__":
    unittest.main()
