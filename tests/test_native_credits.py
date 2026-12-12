from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.native_credits import audit, granted
from local_self_modeling.validation import read_validation


class NativeCreditsTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.report = read_validation(root / "results/native-credits.json.gz")

    def test_grant_reads_only_local_wires(self):
        class Ports:
            adj = {("F", "in0"): ("F", "out0"), ("F", "in1"): ("g1", 1)}

        self.assertFalse(granted(Ports))
        Ports.adj["F", "in1"] = ("F", "out1")
        self.assertTrue(granted(Ports))

    def test_recovery_and_matched_intervention(self):
        audit(self.report)
        runs = self.report["runs"]
        for group in (runs[:4], runs[4:]):
            for run in group:
                self.assertEqual(run["row"], group[0]["row"])
                self.assertEqual(run["returns"], 1848)
                self.assertTrue(run["wait_after_delivery"])
                self.assertEqual(run["work_steps"], 3516)
        self.assertEqual(runs[0]["row"][0], runs[4]["row"][0])
        self.assertEqual(runs[0]["model"][1], runs[4]["model"][1])
        self.assertNotEqual(runs[0]["row"][1][2], runs[4]["row"][1][2])
        self.assertEqual(runs[0]["row"][3], [4, 0, 0, 0])
        self.assertEqual(runs[0]["state"], 2)

    def test_early_reuse_rejected(self):
        run = self.report["runs"][0]
        run["grants"][1][1] -= 1
        # Even a self-consistent graph size cannot authorize reuse.
        run["admit"][1][1] += 2
        with self.assertRaisesRegex(ValueError, "unauthorized reuse"):
            audit(self.report)

    def test_missing_leaf_and_false_grant(self):
        self.assertTrue(self.report["faults"]["after_spurious"])
        self.assertEqual(self.report["faults"]["reservation_excess"], 2)
        self.report["gaps"].pop()
        with self.assertRaises(EvidenceError):
            audit(self.report)

    def test_wait_until_last_release(self):
        run = self.report["runs"][0]
        self.assertEqual(run["final_inputs"], [[0, 307, False, True]] * 6)
        run["final_inputs"][0][2] = True
        with self.assertRaises(EvidenceError):
            audit(self.report)
