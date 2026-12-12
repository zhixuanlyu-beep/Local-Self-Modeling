from pathlib import Path
import unittest

from local_self_modeling.active_outcomes import BLANK, choices, evidence, update
from local_self_modeling.active_outcomes_reference import verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.validation import read_validation


class ActiveOutcomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.report = read_validation(root / "results/active-outcomes.json.gz")

    def test_independent_archive_and_forged_guarantee(self):
        self.assertEqual(verify(self.report), 136)
        regenerated = evidence()
        self.assertEqual(regenerated, self.report)
        regenerated["graphs"][0]["worst"][0] = 10
        with self.assertRaises(EvidenceError):
            verify(regenerated)

    def test_failure_clears_publication_and_old_evidence(self):
        self.assertEqual(update(4, (12, 6, True), 0, False), (13, 0, False))
        self.assertEqual(update(2, BLANK, 2, True), (0, 1, False))
        self.assertEqual(choices(2, 1, "active", 15), [1, 3])
        self.assertEqual(choices(4, 1, "active", 15), [1, 2, 3])

    def test_all_start_bounds_and_random_loop(self):
        for g in self.report["graphs"]:
            width = g["width"]
            if g["policy"] == "active":
                self.assertNotIn(-1, g["worst"])
                self.assertEqual(max(g["worst"]), 14 if width == 4 else 5)
            elif g["policy"] == "random":
                self.assertEqual(g["worst"][0], -1)
                self.assertEqual(set(g["to_trap"]), {-1})
            elif g["menu"] == 5:
                self.assertEqual(g["shortest"][0], -1)
                self.assertEqual(g["to_trap"][0], 0)

    def test_passive_cycle_can_outperform_active(self):
        self.assertEqual({v for w, _, v in self.report["cyclic"] if w == 4}, {8})
        self.assertEqual({v for w, _, v in self.report["cyclic"] if w == 2}, {4, 5})
        self.assertEqual(self.report["covers"], [[15], [3, 6, 9, 12]])

    def test_unannounced_change_preserves_failure_segments(self):
        runs = self.report["runs"]
        totals = [sum(s["first"] is not None for r in runs[i:i + 16] for s in r["segments"])
                  for i in range(0, 96, 16)]
        self.assertEqual(totals, [72, 39, 0, 80, 79, 0])
        self.assertEqual(self.report["controls"]["stopped"], [12, 0, True])
        self.assertEqual(self.report["controls"]["monitored"], [13, 0, False])
