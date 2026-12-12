from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.native_overlap import audit
from local_self_modeling.validation import read_validation


class NativeOverlapTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.report = read_validation(root / "results/native-overlap.json.gz")
        self.runs = self.report["runs"]

    def test_window_and_order_independence(self):
        audit(self.report)
        self.assertEqual(len(self.runs), 8)
        for group in (self.runs[:4], self.runs[4:]):
            self.assertEqual({(r["window"], r["order"]) for r in group},
                             {(w, o) for w in (2, 3) for o in ("first", "last")})
            for run in group:
                self.assertEqual(run["rows"], group[0]["rows"])
                self.assertTrue(all(live > 0 for _, _, live in run["releases"]))
                self.assertEqual(run["steps"], 3336)
                self.assertLess(run["crossing"][0], 556)
                self.assertEqual(run["crossing"][2], 1)
                self.assertIsNone(run["second_before_first"])

    def test_same_history_then_inverted_action(self):
        normal, inverted = self.runs[0]["rows"], self.runs[4]["rows"]
        self.assertEqual(normal[0], inverted[0])
        self.assertEqual(normal[1][:2], inverted[1][:2])
        self.assertNotEqual(normal[1][2:], inverted[1][2:])
        self.assertEqual(normal[3], [4, 0, 0, 0])
        self.assertEqual(normal[4][1], 2)

    def test_append_alone_does_not_enable_private_pairs(self):
        controls = self.report["controls"]
        self.assertEqual(len(controls["waiting"]), 1)
        self.assertEqual([count for _, count, _ in controls["extensions"]], [0] * 6)
        self.assertEqual(controls["models"], [1] + [None] * 6)
        self.assertEqual(controls["withheld_steps"], 426)

    def test_reject_early_admission_and_false_model(self):
        run = self.runs[0]
        run["admissions"][2] -= 1
        with self.assertRaises(EvidenceError):
            audit(self.report)
        run["admissions"][2] += 1
        run["releases"][0][1] = 0
        with self.assertRaises(EvidenceError):
            audit(self.report)
