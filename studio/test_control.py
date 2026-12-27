"""Offline tests for the agent and browser sharing one local Studio session."""
import sys
import unittest
from unittest.mock import patch

from . import control, live, server
from .planner import HERE, MODEL, read


class Controller(unittest.TestCase):
    def setUp(self):
        self.jobs = server.Jobs()
        self.jobs.library = {"llama31": (MODEL, None, dict(name="Demo", issue=None))}
        self.cfg = dict(model="llama31", subjects={"programming": 3}, saving=5)
        self.version = self.jobs.api("/snapshot", dict(version=0, config=self.cfg))["version"]

    def call(self, *args):
        with patch.object(sys, "argv", ["control", *args]), patch.object(control, "Session") as session, \
                patch.object(live, "inventory", return_value=self.jobs.library):
            session.return_value.send.side_effect = self.jobs.api
            return control.main()

    def test_presets(self):
        presets = self.call("presets")
        self.assertEqual(len({p["id"] for p in presets}), 12)
        self.assertEqual(len(presets), len(read(HERE / "presets.json")))
        for preset in presets:
            self.assertTrue(preset["subjects"])
            for domain, value in preset["subjects"].items():
                self.assertIn(domain, live.SUBJECTS)
                self.assertIn(value, (1, 2, 3))

    def test_preview_and_apply(self):
        before = self.call("current")
        self.call("suggest", "--preset", "code", "--saving", "6")
        self.assertEqual(before, self.call("current"))
        response = self.call("apply", "--version", str(self.version), "--preset", "code", "--saving", "6")
        state = self.call("current")
        self.assertEqual(state, response["draft"])
        self.assertEqual(state["config"]["saving"], 6)
        self.assertEqual(state["config"]["weights"], [3, 3, 0])
        self.assertFalse(state["busy"])
        self.assertGreater(state["version"], self.version)

    def test_concurrent_edit(self):
        self.jobs.api("/snapshot", dict(version=self.version, config=self.cfg))
        for command in ("apply", "build"):
            with self.assertRaisesRegex(ValueError, "stale"):
                self.call(command, "--version", str(self.version))
        for route in ("/apply", "/start-current"):
            with self.assertRaises(ValueError):
                self.jobs.api(route, dict(version=self.version, config=self.cfg))
        self.assertIsNone(self.jobs.worker)

    def test_analysis(self):
        report = dict(status="rejected", config=dict(example="private"), reasons=["sql"],
                      before_vram=22000000, after_vram=20000000,
                      domains=[dict(domain="sql", weight=3, before=1),
                               dict(domain="statistics", weight=1, before=0)],
                      details=[dict(id="q1", was_correct=True, correct=False),
                               dict(id="q2", was_correct=False, correct=True)])
        with patch.object(server, "history", return_value={"example-run": report}):
            result = self.call("analyze", "example-run")
        self.assertEqual(result["saved_mb"], 2)
        self.assertEqual(result["lost_ids"], ["q1"])
        self.assertEqual(result["weak_baselines"], ["statistics"])
        self.assertNotIn("example", result["config"])
        self.assertIn("Reduce compression", result["next_step"])
