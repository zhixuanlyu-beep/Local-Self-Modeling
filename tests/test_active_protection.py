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

    def test_cumulative_latches(self):
        report = read_validation(ROOT / "results/active-cell-latches.json.gz")
        with self.assertRaises(EvidenceError):
            verify(report)
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            one = compile_walk(a, "active_protection.cpp")
            two = compile_walk(b, "active_protection_reference.cpp")
            for i, group in enumerate(report["groups"]):
                winners = [r for r in group["runs"] if r["score"] == 16]
                self.assertEqual(len(winners), (6, 6, 10, 61, 58, 96)[i])
                witness = next(r for r in winners if all(r[k] for k in ("partial", "low_effect", "high_effect")))
                args = (group["size"], 5+i%3, witness["seed"], 262144)
                self.assertEqual(run_seed((one, *args)), witness)
                self.assertEqual(replay((two, *args)), witness)
