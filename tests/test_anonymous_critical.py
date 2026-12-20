"""Critical mistakes and the difference between clipping an endpoint and a prefix."""
from copy import deepcopy
from itertools import product
from random import Random
import unittest

from local_self_modeling import anonymous_critical as game
from local_self_modeling import anonymous_critical_checks as checks
from local_self_modeling.anonymous_exact import expand
from local_self_modeling.validation import canonical_json, read_json
from scripts import audit_anonymous_critical as audit


def packed(x):
    return read_json(canonical_json(x))


class CriticalTests(unittest.TestCase):
    def physical(self, rule, w):
        self.assertEqual(set(w["z"][:w["k"]]), {0, 1})
        v, q = w["local"].copy(), w["initial"]
        for j, (i, g) in enumerate(w["word"]):
            self.assertLess(i, w["k"] if g else w["n"])
            if "paper" in w:
                self.assertEqual(v[i], w["bit"] if not j else last)
            code = rule[4*q+2*v[i]+g]
            self.assertNotEqual(code % 2, w["z"][i] ^ (w["r"]*g))
            q = code//4
            v[i] = last = code//2 % 2
        self.assertEqual((v, q), (w["final_local"], w["final_shared"]))

    def test_all_one_state_tables(self):
        for rule in product(range(4), repeat=4):
            for bit in (0, 1):
                result = game.challenge(rule, 2, bit=bit)
                self.assertEqual(len(result["word"]), 8)
                self.physical(rule, result)
                audit.follow_policy(packed(result))

    def test_orientation_upper_and_compact_rules(self):
        rand = Random(4677)
        for k in (2, 3, 6, 17, 107):
            for n in (k, 2*k-1, 2*k, 2*k+1, 5*k):
                for table, q in ((game.upper_slots(n, k), 0),
                                 ([rand.randrange(60) for _ in range(30)], rand.randrange(15))):
                    result = game.orientation(table, n, k, q)
                    self.assertEqual(len(result["word"]), n+min(n, 2*k))
                    self.assertEqual(q, result["initial"])
                    self.physical(expand(dict(slots=table)), result)
        for n in range(2, 6):
            for k in range(2, n+1):
                self.assertGreater(audit.numbered(n, k), 0)
        for a in range(2, 7):
            self.assertEqual(checks.orientation_tree(a), audit.offsets(a))

    def test_all_short_patterns_and_restarts(self):
        cases = list(checks.reductions())
        expected = list(audit.reductions())
        self.assertEqual(len(cases), 888)
        self.assertEqual(sorted(expected), sorted((tuple(d["letters"]), tuple(d["ranks"]),
                                                   d["skipped"]) for d in cases))
        self.assertEqual({d["ranks"][0] for d in cases}, set(range(1, 7)))
        for k in (2, 3):
            tree = checks.critical_tree(k, cases)
            self.assertEqual(tree, audit.tree(k, expected))
            self.assertEqual(tree["seeds"], 42)
            self.assertGreater(sum(layer[2] for layer in tree["layers"]), 0)
        with self.assertRaises(ValueError):
            game.reduce_pattern([(0, 0, 1)], None)

    def test_clipped_world_and_bad_annotations(self):
        example = packed(checks.samples(6)["general"][0])
        audit.verify_path(example, 12, 6, False, False)
        self.assertIsNotNone(example["clip"])
        self.assertGreater(example["skipped"], 0)
        self.assertNotEqual(example["initial"], example["paper_start"])
        for field, val in [("clip", None), ("initial", -1), ("skipped", 0),
                           ("bit", 1-example["bit"]), ("ranks", []), ("switch", 0)]:
            with self.assertRaises(ValueError):
                audit.verify_path({**example, field: val}, 12, 6, False, False)
        for field in ("paper", "word"):
            changed = deepcopy(example)
            changed[field][-1][-1] ^= 1
            with self.assertRaises(ValueError):
                audit.verify_path(changed, 12, 6, False, False)

    def test_both_ablations(self):
        for k, omit in product((3, 4, 6, 23), ("clip", "repeat")):
            d = packed(checks.control(k, omit))
            audit.check_control(d)
            d["needs"][0][0] -= 1
            with self.assertRaises(ValueError):
                audit.check_control(d)

    def test_invalid_rules(self):
        for table in ([], [0], [0, 4], [True, 0]):
            with self.assertRaises(ValueError):
                game.orientation(table, 4, 2)
        for rule, k, q, bit in [([0]*4, 1, 0, 0), ([0]*4, 2, 1, 0),
                                ([0]*4, 3, 0, 2), ([0]*3, 2, 0, 0)]:
            with self.assertRaises(ValueError):
                game.challenge(rule, k, q, bit)


if __name__ == "__main__":
    unittest.main()
