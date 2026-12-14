import json
import unittest

from local_self_modeling import formation_ablation as fa
from local_self_modeling.local_emergence_reference import neighbors
from local_self_modeling.validation import read_validation


class FormationAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = read_validation(fa.SOURCE)["profiles"]
        cls.report = json.loads(fa.REPORT.read_text())

    def test_flat_cycle_and_scan(self):
        standard = self.profiles["standard"]["scores"]
        repaired = self.profiles["repaired"]["scores"]
        self.assertTrue(all(v == repaired[i ^ 12288] for i, v in enumerate(standard)))
        masks = fa.MASKS
        self.assertEqual(set(masks), set(neighbors(0)))
        for name, data in self.profiles.items():
            scores = data["scores"]
            i = 0
            for m in masks * 2:
                i ^= m
                self.assertEqual(scores[i], 8)
            self.assertEqual(i, 0)
            stats = self.report["profiles"][name]
            self.assertEqual(fa.sweep_bound(scores), stats["permutation_bound"])
            self.assertEqual(fa.periodic_count(scores), 0 if name == "blocked" else 2740)
            self.assertEqual(stats["permutation_bound"]["max_coverage"],
                             0 if name == "blocked" else 38)

    def test_necessary_masks_and_forward_replay(self):
        # Fresh forward image sets, without ranks, compiler, step or backward preimage.
        word = self.report["word_indices"]["reduced"]
        self.assertEqual(len(word), 409)
        self.assertEqual(set(word), set(fa.REDUCED))
        self.assertEqual(len(set(word)), 13)
        for name in ("standard", "repaired"):
            scores = self.profiles[name]["scores"]
            bound = fa.lower_bound(scores)
            self.assertEqual(bound, self.report["profiles"][name]["palette_bound"])
            self.assertEqual(bound["minimum_bound"], 13)
            for mask, (v, score, other) in bound["mandatory_bit_witnesses"].items():
                self.assertEqual((score, other), (14, 12))
                self.assertEqual([v ^ j for j in neighbors(v) if scores[j] >= score],
                                 [int(mask)])
            live = {i for i, score in enumerate(scores) if score < 16}
            for k in word:
                m = fa.MASKS[k]
                live = {i if scores[i] > scores[i ^ m] else i ^ m
                        for i in live if scores[i ^ m] != 16}
            self.assertFalse(live)

    def test_unreachable_and_short_word_controls(self):
        with self.assertRaises(ValueError):
            fa.compile_word([8], [-1], (0,))
        s = self.profiles["standard"]["scores"]
        self.assertEqual(fa.covered(s, [], "neutral"), 4)
        self.assertEqual(fa.covered(s, [9], "neutral"), 8)
        self.assertEqual(fa.covered(s, [9, 9], "neutral"), 8)
        self.assertIsNone(fa.lower_bound(self.profiles["blocked"]["scores"]))
