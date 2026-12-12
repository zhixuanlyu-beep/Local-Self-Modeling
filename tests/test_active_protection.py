import unittest
from tempfile import TemporaryDirectory

from local_self_modeling.active_cell_persistence import compile_walk
from local_self_modeling.active_cell_protection import run_seed
from local_self_modeling.active_cell_protection_reference import replay, verify
from local_self_modeling.evidence import EvidenceError, check_replay
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ActiveProtectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read_validation(ROOT / "results/active-cell-protection.json.gz")

    def test_controls(self):
        counts = (0, 0, 0, 0, 28, 0, 0, 0, 28, 174)
        for group, hits in zip(self.report["groups"], counts, strict=True):
            rows = group["runs"]
            self.assertEqual(len(rows), 256)
            self.assertEqual(sum(r["score"] == 16 for r in rows), hits)
            for r in rows:
                self.assertEqual(r["steps"]*16, r["timeouts"]+r["deployments"])
                if r["score"] < 16:
                    self.assertEqual(r["steps"], 262144)
                if group["rule"] == "low":
                    self.assertEqual(r["commits"], r["steps"])
                if group["rule"] == "high-bypass":
                    self.assertEqual(r["high_effect"], 0)
                if group["rule"] != "total":
                    self.assertEqual(r["commits"]+r["low_effect"], r["steps"])

    def test_paired_replay(self):
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            one = compile_walk(a, "active_protection.cpp")
            two = compile_walk(b, "active_protection_reference.cpp")
            for mode in range(5):
                for n in (5, 8):
                    args = (n, mode, 94, 262144)
                    row = replay((two, *args))
                    self.assertEqual(row, run_seed((one, *args)))
                    self.assertEqual(row, self.report["groups"][mode+5*(n==8)]["runs"][94])
            for key in ("sha256", "partial", "cells", "score"):
                with self.assertRaises(EvidenceError):
                    check_replay(dict(row, **{key: None}), row, "trial")
        with self.assertRaises(EvidenceError):
            verify(dict(self.report, groups=self.report["groups"][:-1]))
