import unittest
from tempfile import TemporaryDirectory

from local_self_modeling.active_cell_persistence import compile_walk
from local_self_modeling.active_cell_receipts import run_seed
from local_self_modeling.active_cell_receipts_reference import replay, verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ActiveReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = read_validation(ROOT / "results/active-cell-receipts.json.gz")

    def test_censoring_and_commands(self):
        for group, count in zip(self.archive["groups"], (0, 12, 18, 0, 106, 156), strict=True):
            rows = group["runs"]
            self.assertEqual([r["seed"] for r in rows], list(range(256)))
            self.assertEqual(sum(r["score"] == 16 for r in rows), count)
            for row in rows:
                tasks = row["tasks"]
                self.assertEqual(tasks, row["timeouts"] + row["deployments"])
                self.assertTrue(tasks <= row["probes"] <= 2*tasks)
                if row["score"] == 16:
                    self.assertEqual(row["entry"] + 16, row["confirmed"])
                    self.assertEqual(tasks, row["confirmed"])
                else:
                    self.assertIsNone(row["confirmed"])
                    self.assertEqual(tasks, 2**22)

    def test_replay_and_first_confirmation(self):
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            first = compile_walk(a, "active_receipts.cpp")
            second = compile_walk(b, "active_receipts_reference.cpp")
            for n in (5, 8):
                for mode in range(3):
                    job = (n, mode, 35, 23920)
                    row = run_seed((first, *job))
                    self.assertEqual(row, replay((second, *job)))
            self.assertEqual(row, self.archive["groups"][5]["runs"][35])
            self.assertEqual(row["confirmed"], 23920)
            before = replay((second, 8, 2, 35, 23904))
            self.assertLess(before["score"], 16)
            self.assertIsNone(before["entry"])

    def test_reject_missing_group_and_early_goal(self):
        with self.assertRaises(EvidenceError):
            verify(dict(self.archive, groups=self.archive["groups"][1:]))
        with self.assertRaises(EvidenceError):
            verify(dict(self.archive, early_goal=True))
