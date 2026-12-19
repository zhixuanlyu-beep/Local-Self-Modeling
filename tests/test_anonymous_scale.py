"""Suffix joins must use one common physical state for every response branch."""
from copy import deepcopy
from pathlib import Path
import unittest

from local_self_modeling.anonymous_suffix_scale import ARCHIVE, join
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_scale as indexed
from scripts import audit_anonymous_suffix as old


class SuffixScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.result = read_validation(root/"results/anonymous-suffix-scale.json.gz")["result"]
        cls.data = read_validation(ARCHIVE)

    def test_claims_and_scopes(self):
        records = self.result["lower"]
        self.assertEqual([p["spec"][:4] for p in records],
                         [[False, 5, 4, 11], [False, 6, 4, 13], [True, 7, 7, 16],
                          [True, 7, 5, 15], [True, 8, 5, 17]])
        self.assertEqual(sum(p["spec"][-1] for p in records), 301179)
        self.assertEqual(sum(p["pairs"] for p in records), 1693698)
        self.assertEqual([p["spec"] for p in self.result["upper"]],
                         [[3, 3, 7, 32], [4, 3, 9, 68], [5, 4, 12, 67],
                          [6, 4, 14, 128], [7, 5, 17, 136]])

    def test_cut_does_not_change_proof(self):
        smaller = read_validation(ARCHIVE.parents[1]/"anonymous-suffix.json.gz")["result"]
        proof = dict(smaller["lower"][0], orientation=False)
        for cut in range(1, 7):
            result = join(proof, cut=cut)
            self.assertEqual((result["shortest"], result["longest"]), (7, 11))
            self.assertGreater(result["pairs"], 0)
        with self.assertRaises(ValueError):
            join(proof, cut=7)

    def test_partial_oriented_proof(self):
        proof = self.data["lower"][3]
        spec = [proof[k] for k in ("orientation", "n", "k", "ceiling", "root")]
        self.assertEqual(dict(spec=spec, **join(proof)), self.result["lower"][3])
        self.assertEqual(old.refutation(proof, orientation=True), (16, 24, 256))
        bad = deepcopy(proof)
        bad["nodes"][-1][0] = 2
        with self.assertRaises(ValueError):
            old.refutation(bad, orientation=True)
        with self.assertRaises(ValueError):
            join(bad)

    def test_two_feasible_halves_must_intersect(self):
        # Three identical upward demands cannot all fail on two bodies.
        proof = dict(n=2, k=2, orientation=True, root=3, ceiling=2,
                     nodes=[[0, j, j, j, j] for j in range(3)])
        with self.assertRaisesRegex(ValueError, "no physical suffix"):
            old.refutation(proof, orientation=True)
        for cut in (1, 2):
            with self.assertRaisesRegex(ValueError, "no common world"):
                join(proof, cut=cut)

    def test_exact_indexed_upper_and_tampering(self):
        for table, record in zip(self.data["upper"], self.result["upper"], strict=True):
            n, low, cost, count = record["spec"]
            self.assertEqual(len(table["slots"]), count*2)
            for panel in record["panels"]:
                indexed.panel_check(table["slots"], n, panel["k"], cost, panel)
        table = self.data["upper"][0]
        bad = deepcopy(self.result["upper"][0]["panels"][0])
        bad["witness"]["word"][0][0] = 3
        with self.assertRaises(ValueError):
            indexed.panel_check(table["slots"], 3, 3, 7, bad)
        with self.assertRaisesRegex(ValueError, "excessive"):
            indexed.validate_rule(table["slots"], 3, 3, 1, 6)
