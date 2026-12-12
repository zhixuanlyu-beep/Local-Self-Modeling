from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.native_cycle_closure import audit, controls, physical, recovery
from local_self_modeling.validation import read_validation


class NativeCycleClosureTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "results/native-cycle-closure.json.gz"
        self.report = read_validation(path)
        self.table = {tuple(r["inputs"]): r["row"] for r in self.report["transitions"]}

    def test_complete_interface(self):
        audit(self.report)
        self.assertEqual(len(self.table), 96)
        for inputs, row in self.table.items():
            self.assertEqual(row, physical(inputs))
        self.assertEqual(self.report["drops"], {"gg": 4, "ge": 1, "ee": 2})
        self.assertEqual(self.report["diamonds"]["cases"], 863)
        self.assertEqual({tuple(r["steps"]) for r in self.report["transitions"]}, {(426, 130)})

    def test_recovery_including_stale_record(self):
        for k, by_body in enumerate(self.report["recovery"]):
            for body, ranks in enumerate(by_body):
                self.assertEqual(recovery(self.table, body, k), ranks)
                self.assertEqual(ranks[0][-1], k + 1)
                self.assertEqual(ranks[2 - body][-1], k + 2)
        self.table[0, 0, 0, 1, 0, 0][-1] = 0
        with self.assertRaises(ValueError):
            recovery(self.table, 0, 0)

    def test_matched_intervention_and_failure_loops(self):
        paths = controls(self.table)
        self.assertEqual(paths, self.report["controls"])
        for name in ("blind_loop", "alternating_loop", "masked_loop"):
            self.assertEqual(paths[name][0][0][0], paths[name][-1][1][-1])
        normal, masked = paths["withdraw"][0], paths["masked_loop"][0]
        self.assertEqual(normal[0][:4], masked[0][:4])
        self.assertEqual(normal[1][:2], masked[1][:2])
        self.assertEqual(normal[1][-2:], [2, 0])
        self.assertEqual(masked[1][-2:], [1, 1])

    def test_reject_forged_rank_and_record(self):
        self.report["recovery"][0][0][2][0] = 1
        with self.assertRaises(EvidenceError):
            audit(self.report)
        self.report["recovery"][0][0][2][0] = 2
        self.report["transitions"][0]["row"][-1] = 1
        with self.assertRaises(EvidenceError):
            audit(self.report)
