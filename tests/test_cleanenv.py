"""Clean-environment test — core safety modules must import and work
with optional accelerator/GUI deps BLOCKED (torch, flet, numpy,
requests, psutil). Runs in a subprocess with an import hook so a
missing optional dep can never be masked by the dev environment.
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BLOCKER = r'''
import sys

BLOCKED = {"torch", "flet", "numpy", "requests", "psutil",
           "flet_canvas", "sounddevice", "cv2", "PIL"}

class Blocker:
    def find_module(self, name, path=None):
        if name.split(".")[0] in BLOCKED:
            return self
        return None
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked optional dep: {name}")
        return None
    def load_module(self, name):
        raise ImportError(f"blocked optional dep: {name}")

sys.meta_path.insert(0, Blocker())
for m in list(sys.modules):
    if m.split(".")[0] in BLOCKED:
        del sys.modules[m]
'''

CORE_SMOKE = r'''
import json, tempfile
from pathlib import Path

# these must work with NO optional deps — they are the safety floor
from core import policy, contracts, migrate, securelog, prefs, secrets

# policy: real authorize path
d = policy.PolicyEngine()
from core.policy import Principal, Operation, Resource
dec = d.authorize(
    Principal(id="u", kind="user"),
    Operation(category="file_write", action="x"),
    Resource(scope="fs:/tmp"))
assert isinstance(dec.allowed, bool)

# contracts: validators
contracts.validate_mapping({"a": 1}, {"a": int})
try:
    contracts.validate_mapping({}, {"a": int})
    raise SystemExit("contract validation failed to reject")
except contracts.ContractError:
    pass

# migrate: atomic store roundtrip in temp dir
with tempfile.TemporaryDirectory() as td:
    s = migrate.AtomicJSONStore(Path(td) / "s.json")
    s.save({"k": 1})
    assert s.load()["k"] == 1
    s.path.write_text("{corrupt", encoding="utf-8")   # raw corrupt
    assert s.load() == {}          # quarantine + default

# securelog: redaction works without optional deps
assert "***" in securelog._redact("token=abc123secret") or \
       securelog._redact("token=abc123secret") != "token=abc123secret"

# prefs: validation rejects reserved keys
with tempfile.TemporaryDirectory() as td:
    pm = prefs.PreferenceStore(Path(td) / "p.json")
    try:
        pm.set("api_key", "x", category="style")
        raise SystemExit("prefs accepted reserved key")
    except prefs.PrefError:
        pass

print("CLEAN_ENV_OK")
'''


class TestCleanEnv(unittest.TestCase):
    def test_core_safety_floor_without_optionals(self):
        code = BLOCKER + CORE_SMOKE
        r = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT), capture_output=True, text=True,
            timeout=60)
        self.assertEqual(r.returncode, 0,
                         f"clean-env failed:\n{r.stderr[-2000:]}")
        self.assertIn("CLEAN_ENV_OK", r.stdout)

    def test_blocker_actually_blocks(self):
        """Sanity: the blocker itself works — torch import fails."""
        code = BLOCKER + "import torch"
        r = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT), capture_output=True, text=True,
            timeout=30)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
