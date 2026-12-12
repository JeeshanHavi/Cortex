"""Tests for core/scheduler.py + workflow schedules."""
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import scheduler, workflows


def fake_handle(cmd, ask=None, web=False):
    return f"ok:{cmd}"


class TestScheduler(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = workflows.DATA_FILE
        workflows.DATA_FILE = Path(self.dir.name) / "wf.json"

    def tearDown(self):
        workflows.DATA_FILE = self._old
        self.dir.cleanup()

    def test_interval_next_run(self):
        # never ran → due now
        wf = {"name": "a", "schedule": {"kind": "interval",
                                       "minutes": 30}}
        now = datetime(2026, 1, 1, 12, 0, 0)
        self.assertEqual(scheduler.next_run_for(wf, now),
                         "2026-01-01 12:00:00")
        # ran recently → next = last + interval
        wf["last_scheduled"] = "2026-01-01 11:50:00"
        self.assertEqual(scheduler.next_run_for(wf, now),
                         "2026-01-01 12:20:00")
        # ran long ago → overdue, reports now
        wf["last_scheduled"] = "2026-01-01 10:00:00"
        self.assertEqual(scheduler.next_run_for(wf, now),
                         "2026-01-01 12:00:00")

    def test_interval_never_run_is_due_now(self):
        workflows.save("a", ["cmd"], schedule={
            "kind": "interval", "minutes": 30})
        due = scheduler.due(datetime(2026, 1, 1, 12, 0, 0))
        self.assertEqual(len(due), 1)

    def test_interval_not_due_before_elapse(self):
        workflows.save("a", ["cmd"], schedule={
            "kind": "interval", "minutes": 30})
        workflows._load()  # touch
        # simulate a recent scheduled run
        data = workflows._load()
        data["workflows"][0]["last_scheduled"] = "2026-01-01 11:50:00"
        workflows._save(data)
        due = scheduler.due(datetime(2026, 1, 1, 12, 0, 0))
        self.assertEqual(due, [])

    def test_daily_next_run(self):
        wf = {"name": "b", "schedule": {"kind": "daily",
                                       "time": "08:30"}}
        before = datetime(2026, 1, 1, 7, 0, 0)
        after = datetime(2026, 1, 1, 9, 0, 0)
        self.assertEqual(scheduler.next_run_for(wf, before),
                         "2026-01-01 08:30:00")
        self.assertEqual(scheduler.next_run_for(wf, after),
                         "2026-01-02 08:30:00")

    def test_manual_never_due(self):
        workflows.save("m", ["cmd"])  # no schedule
        self.assertEqual(scheduler.due(), [])

    def test_tick_runs_due_workflow(self):
        workflows.save("t", ["do thing"], schedule={
            "kind": "interval", "minutes": 5})
        res = scheduler.tick(handle=fake_handle)
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0]["ok"])
        self.assertTrue(res[0]["scheduled"])
        # second tick immediately → not due again
        self.assertEqual(scheduler.tick(handle=fake_handle), [])

    def test_schedule_validation(self):
        with self.assertRaises(ValueError):
            workflows.save("x", ["c"], schedule={
                "kind": "interval", "minutes": 0})
        with self.assertRaises(ValueError):
            workflows.save("x", ["c"], schedule={
                "kind": "daily", "time": "nope"})
        w = workflows.save("y", ["c"], schedule={
            "kind": "interval", "minutes": 15})
        self.assertEqual(w["schedule"]["minutes"], 15)

    def test_schedule_preserved_on_resave(self):
        workflows.save("p", ["c"], schedule={
            "kind": "daily", "time": "09:00"})
        workflows.run("p", handle=fake_handle)
        # re-save without schedule arg → manual (explicit change)
        workflows.save("p", ["c2"])
        self.assertEqual(workflows.get("p")["schedule"], {})
        self.assertEqual(workflows.get("p")["runs"], 1)  # history kept


if __name__ == "__main__":
    unittest.main()
