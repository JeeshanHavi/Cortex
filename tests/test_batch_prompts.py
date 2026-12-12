"""Tests for prompts 19-29 modules."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TestSpeculative(unittest.TestCase):
    def test_ollama_no_speculative(self):
        from brain import speculative as sp
        cap = sp.capability("ollama")
        self.assertFalse(cap["speculative"])
        self.assertIn("llama.cpp", cap["note"])

    def test_eligibility_blocks_low_mem(self):
        from brain import speculative as sp
        r = sp.eligible("ollama", free_mb=1000)
        self.assertFalse(r["eligible"])
        self.assertTrue(r["auto_disabled"])

    def test_verify_benefit_requires_quality(self):
        from brain import speculative as sp
        def base(p): return {"tok_s": 10, "text": "A"}
        def fast_bad(p): return {"tok_s": 20, "text": "B"}
        r = sp.verify_benefit(fast_bad, base, ["x"])
        self.assertFalse(r["accepted"])   # speed but different output
        def fast_good(p): return {"tok_s": 20, "text": "A"}
        r2 = sp.verify_benefit(fast_good, base, ["x"])
        self.assertTrue(r2["accepted"])


class TestThermal(unittest.TestCase):
    def test_no_sensors_is_normal(self):
        from compute import thermal
        with mock.patch.object(thermal, "_probe",
                               return_value={"cpu_temp_c": None,
                                             "gpu_temp_c": None,
                                             "on_battery": None,
                                             "source": "none"}):
            for _ in range(6):
                v = thermal.sample_once()
        self.assertEqual(v["level"], "normal")

    def test_hot_escalates_with_hysteresis(self):
        from compute import thermal
        hot = {"cpu_temp_c": None, "gpu_temp_c": 85.0,
               "on_battery": False, "source": "test"}
        with mock.patch.object(thermal, "_probe", return_value=hot):
            levels = [thermal.sample_once()["level"] for _ in range(4)]
        self.assertEqual(levels[-1], "hot")   # needs 3 consecutive

    def test_battery_policy(self):
        from compute import thermal
        thermal.set_policy("battery")
        try:
            a = thermal.advise()
            self.assertFalse(a["bench_ok"])
            self.assertLess(a["bg_scale"], 1.0)
            self.assertTrue(a["interactive_untouched"])
        finally:
            thermal.set_policy("auto")

    def test_unknown_policy_rejected(self):
        from compute import thermal
        with self.assertRaises(ValueError):
            thermal.set_policy("turbo")


class TestCpuSched(unittest.TestCase):
    def test_audit_shape(self):
        from compute import cpusched
        a = cpusched.audit()
        self.assertIn("logical_cpus", a)
        self.assertIn("python_pools", a)
        self.assertIn("native_env", a)
        self.assertIn("oversubscription_risk", a)

    def test_scoped_env_does_not_mutate(self):
        from compute import cpusched
        env = {"PATH": "x"}
        out = cpusched.apply_scoped_env(env, 4)
        self.assertEqual(env, {"PATH": "x"})   # original untouched
        self.assertEqual(out["OLLAMA_NUM_THREAD"], "4")

    def test_recommended_threads_bounded(self):
        from compute import cpusched
        r = cpusched.recommended_threads("ollama")
        self.assertLessEqual(r["suggest"], cpusched.logical_cpus())


class TestAutotune(unittest.TestCase):
    def test_candidates_exclude_quality_affecting(self):
        from compute import autotune
        c = autotune.candidates("llama3.2")
        self.assertTrue(all("temperature" not in str(x) for x in c))
        self.assertTrue(all(x.get("quality_affecting") is False
                            for x in c))

    def test_tune_bounded_and_cached(self):
        from compute import autotune
        calls = []
        def probe(cfg):
            calls.append(cfg)
            return {"ok": True}
        autotune._CACHE.unlink(missing_ok=True)
        r1 = autotune.tune("testmodel", probe, max_probes=3)
        self.assertFalse(r1["cached"])
        self.assertLessEqual(len(calls), 3)
        r2 = autotune.tune("testmodel", probe, max_probes=3)
        self.assertTrue(r2["cached"])   # fingerprint hit

    def test_abort_on_failure(self):
        from compute import autotune
        autotune._CACHE.unlink(missing_ok=True)
        def probe(cfg): return {"ok": False, "error": "boom"}
        r = autotune.tune("m2", probe, max_probes=6)
        self.assertIsNotNone(r["profile"]["aborted"])


class TestPlacement(unittest.TestCase):
    def test_ollama_rejects_tensor_split(self):
        from compute import placement
        v = placement.validate_plan({"runtime": "ollama",
                                     "strategy": "tensor_parallel"})
        self.assertFalse(v["ok"])
        self.assertIn("unsupported", v["reasons"][0])

    def test_single_device_ok(self):
        from compute import placement
        v = placement.validate_plan({"runtime": "ollama",
                                     "strategy": "single"})
        self.assertTrue(v["ok"])

    def test_transfer_cost_labeled_estimate(self):
        from compute import placement
        r = placement.transfer_cost_estimate(4000, 50, "pcie3")
        self.assertEqual(r["est_label"], "ESTIMATE")
        self.assertIn("verdict", r)

    def test_recommend_single_device(self):
        from compute import placement
        top = {"devices": [{"name": "RTX 3060", "mem_mb": 12000,
                            "vendor": "NVIDIA"},
                           {"name": "Intel UHD", "mem_mb": 2000,
                            "integrated": True}]}
        r = placement.recommend(top, 4000)
        self.assertEqual(r["plan"], "single_device")
        self.assertIn("RTX", r["device"])


class TestWorkerSup(unittest.TestCase):
    def test_reference_worker_targets_infer_worker_module(self):
        # architecture audit requires every module be exercised —
        # the reference worker IS core/workers/infer_worker.py,
        # spawned via workersup
        from core import workersup
        script = workersup.ensure_worker_script()
        self.assertTrue(script.name == "infer_worker.py")
        self.assertEqual(script.parent.name, "workers")

    def test_reference_worker_roundtrip(self):
        from core import workersup
        w = workersup.spawn_reference()
        try:
            self.assertEqual(w.state, "ready")
            r = w.infer("hello", model="stub")
            self.assertIn("echo:", r["text"])
            h = w.health()
            self.assertTrue(h.get("ok"))
        finally:
            w.stop()
        self.assertEqual(w.state, "stopped")

    def test_unknown_verb_rejected(self):
        from core import workersup
        w = workersup.spawn_reference()
        try:
            with self.assertRaises(workersup.WorkerError):
                w._rpc("rm_rf", {})
        finally:
            w.stop()

    def test_oversize_message_rejected(self):
        from core import workersup
        w = workersup.spawn_reference()
        try:
            with self.assertRaises(workersup.WorkerError):
                w.infer("x" * (workersup.MAX_MSG_BYTES + 10))
        finally:
            w.stop()

    def test_diagnostics(self):
        from core import workersup
        w = workersup.spawn_reference()
        try:
            d = w.diagnostics()
            self.assertEqual(d["protocol"], workersup.PROTOCOL_VERSION)
            self.assertEqual(d["state"], "ready")
        finally:
            w.stop()


class TestModelStore(unittest.TestCase):
    def setUp(self):
        from brain import modelstore as ms
        self._old = ms._REG
        self.dir = tempfile.TemporaryDirectory()
        ms._REG = Path(self.dir.name) / "reg.json"

    def tearDown(self):
        from brain import modelstore as ms
        ms._REG = self._old
        self.dir.cleanup()

    def test_in_use_blocks_delete(self):
        from brain import modelstore as ms
        ms.acquire("m1")
        self.assertFalse(ms.can_delete("m1")["allowed"])
        ms.release("m1")
        self.assertTrue(ms.can_delete("m1")["allowed"])

    def test_quota_status_shape(self):
        from brain import modelstore as ms
        q = ms.quota_status()
        self.assertIn("used_gb", q)
        self.assertIn("quota_gb", q)

    def test_verify_artifact(self):
        from brain import modelstore as ms
        d = Path(self.dir.name)
        good = d / "ok.bin"; good.write_bytes(b"data")
        self.assertTrue(ms.verify_artifact(good)["ok"])
        empty = d / "e.bin"; empty.write_bytes(b"")
        self.assertFalse(ms.verify_artifact(empty)["ok"])
        import hashlib
        h = hashlib.sha256(b"data").hexdigest()
        self.assertTrue(ms.verify_artifact(good, h)["ok"])
        self.assertFalse(ms.verify_artifact(good, "0" * 64)["ok"])


class TestPrecisionEval(unittest.TestCase):
    def test_candidates_from_name(self):
        from brain import precision_eval as pe
        c = pe.candidates({"name": "llama3.2:3b-q4_K_M"})
        self.assertTrue(any(x["quant"] == "q4_K_M" for x in c))

    def test_compare_never_declares_smallest_best(self):
        from brain import precision_eval as pe
        results = [
            {"model": "m", "quant": "q4", "ok": 5, "avg_ms": 100,
             "avg_quality": None, "quality_measured": False},
            {"model": "m", "quant": "q8", "ok": 5, "avg_ms": 200,
             "avg_quality": None, "quality_measured": False}]
        r = pe.compare(results)
        self.assertTrue(all(x["verdict"] == "insufficient_evidence"
                            for x in r["candidates"]))

    def test_quality_regression_flagged(self):
        from brain import precision_eval as pe
        results = [{"model": "m", "quant": "q4", "ok": 3, "avg_ms": 50,
                    "avg_quality": 0.5, "quality_measured": True}]
        r = pe.compare(results)
        self.assertEqual(r["candidates"][0]["verdict"],
                         "possible_quality_regression")


if __name__ == "__main__":
    unittest.main()
