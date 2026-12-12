"""Tests for release.py — artifact building, verification, secrets."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import release


class TestVersion(unittest.TestCase):
    def test_read_version_semver(self):
        v = release.read_version()
        self.assertRegex(v, r"^\d+\.\d+\.\d+$")

    def test_bump_patch(self):
        with tempfile.TemporaryDirectory() as d:
            vf = Path(d) / "VERSION"
            vf.write_text("1.2.3\n")
            orig = release.VERSION_FILE
            release.VERSION_FILE = vf
            try:
                self.assertEqual(release.bump_version("patch"),
                                 "1.2.4")
                self.assertEqual(release.bump_version("minor"),
                                 "1.3.0")
                self.assertEqual(release.bump_version("major"),
                                 "2.0.0")
            finally:
                release.VERSION_FILE = orig

    def test_bump_bad_part(self):
        with self.assertRaises(release.ReleaseError):
            release.bump_version("huge")


class TestExclusions(unittest.TestCase):
    def test_datadbase_excluded(self):
        self.assertTrue(release._excluded(Path("DataBase/api.txt")))
        self.assertTrue(release._excluded(Path("DataBase/x.json")))

    def test_secrets_names_excluded(self):
        for n in ("api.txt", "api.key", ".env", "secrets.json"):
            self.assertTrue(release._excluded(Path("src") / n))

    def test_binaries_excluded(self):
        for n in ("model.pt", "weights.pth", "yolo.onnx",
                  "app.exe", "lib.dll"):
            self.assertTrue(release._excluded(Path("x") / n))

    def test_source_included(self):
        for n in ("core/policy.py", "tests/test_x.py",
                  "README.md", "LICENSE"):
            self.assertFalse(release._excluded(Path(n)))

    def test_pycache_excluded(self):
        self.assertTrue(release._excluded(
            Path("core/__pycache__/x.pyc")))


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_creates_zip_and_manifest(self):
        r = release.build(channel="alpha", out_dir=self.out)
        art = Path(r["artifact"])
        self.assertTrue(art.exists())
        with zipfile.ZipFile(art) as z:
            names = z.namelist()
            self.assertIn("release_manifest.json", names)
            self.assertIn("RELEASE_NOTES.md", names)
            man = json.loads(z.read("release_manifest.json"))
            self.assertEqual(man["channel"], "alpha")
            self.assertIn("files", man)
            for rel, meta in man["files"].items():
                self.assertIn("sha256", meta)
                self.assertIn("bytes", meta)

    def test_no_datadbase_in_artifact(self):
        r = release.build(channel="stable", out_dir=self.out)
        with zipfile.ZipFile(r["artifact"]) as z:
            names = z.namelist()
            leaked = [n for n in names
                      if n.startswith("DataBase")
                      or n.endswith("api.txt")]
            self.assertEqual(leaked, [])

    def test_bad_channel_rejected(self):
        with self.assertRaises(release.ReleaseError):
            release.build(channel="nightly-foo",
                          out_dir=self.out)

    def test_verify_clean_artifact(self):
        r = release.build(channel="beta", out_dir=self.out)
        v = release.verify(Path(r["artifact"]))
        self.assertTrue(v["ok"])
        self.assertEqual(v["corrupt"], [])
        self.assertGreater(v["checked"], 50)

    def test_verify_missing_artifact(self):
        with self.assertRaises(release.ReleaseError):
            release.verify(self.out / "nope.zip")

    def test_claims_recorded(self):
        r = release.build(
            channel="alpha", out_dir=self.out,
            claims={"automated_tests": True,
                    "simulated_backends": True,
                    "hardware_validated": False})
        self.assertTrue(r["manifest"]["claims"]
                        ["automated_tests"])
        self.assertFalse(r["manifest"]["claims"]
                         ["hardware_validated"])

    def test_hmac_signature_when_key_set(self):
        import os
        os.environ["CORTEX_RELEASE_KEY"] = "test-key-123"
        try:
            r = release.build(channel="alpha", out_dir=self.out)
            self.assertIn("signature", r["manifest"])
            self.assertEqual(r["manifest"]["signature"]["alg"],
                             "hmac-sha256")
        finally:
            del os.environ["CORTEX_RELEASE_KEY"]

    def test_no_signature_without_key(self):
        import os
        os.environ.pop("CORTEX_RELEASE_KEY", None)
        r = release.build(channel="alpha", out_dir=self.out)
        self.assertNotIn("signature", r["manifest"])


class TestRollback(unittest.TestCase):
    def test_rollback_target_finds_previous(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "cortex-0.1.0-stable-linux-x.zip").write_bytes(b"1")
            (out / "cortex-0.2.0-stable-linux-x.zip").write_bytes(b"2")
            t = release.rollback_target(
                "cortex-0.2.0-stable-linux-x.zip", out)
            self.assertEqual(t, "cortex-0.1.0-stable-linux-x.zip")

    def test_rollback_target_none_when_single(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "cortex-0.1.0-alpha-linux-x.zip").write_bytes(b"1")
            self.assertIsNone(release.rollback_target(
                "cortex-0.1.0-alpha-linux-x.zip", out))

    def test_list_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "cortex-0.1.0-beta-linux-x.zip").write_bytes(b"x")
            arts = release.list_artifacts(out)
            self.assertEqual(len(arts), 1)
            self.assertEqual(arts[0]["name"],
                             "cortex-0.1.0-beta-linux-x.zip")


if __name__ == "__main__":
    unittest.main()
