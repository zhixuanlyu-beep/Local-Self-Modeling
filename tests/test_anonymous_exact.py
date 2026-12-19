"""Exact controller counts, independent failure cycles and proof checker negatives."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling import anonymous_exact as exact
from local_self_modeling.anonymous_capacity import ranks, strikes
from local_self_modeling.validation import read_json, read_validation
from scripts import audit_anonymous_exact as indexed
from scripts import audit_anonymous_order as order

ROOT = Path(__file__).resolve().parents[1]


class ExactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_validation(ROOT/"results/anonymous-exact.json.gz")["result"]
        cls.checks = read_json((ROOT/"experiments/anonymous-exact-checks.json").read_bytes())

    def test_all_normalized_survivors(self):
        scan = self.data["scan"]
        self.assertEqual(scan["candidates"], 7_812_500_000)
        self.assertEqual(scan["histogram"], [[4, 4], [5, 84], [6, 512], [7, 2464],
                                              [8, 1520], [9, 192], [10, 96]])
        self.assertEqual([p[-1] for p in scan["prefixes"]], [2436, 2436])
        self.assertEqual(len({tuple(row["rule"]) for row in scan["survivors"]}), 4872)
        for row in scan["survivors"]:
            indexed.cycle(row["rule"], row["cycle"], 3, 2)

    def test_forbidden_goal_and_incomplete_cycle(self):
        item = self.data["scan"]["survivors"][0]
        for word in ([], [5], [6], [-1]):
            broken = dict(item["cycle"], word=word)
            with self.assertRaises(ValueError):
                indexed.cycle(item["rule"], broken, 3, 2)
        with self.assertRaisesRegex(ValueError, "no physical cycle"):
            exact.find_cycle(strikes(2), [0, 1, 0], 2, 0)

    def test_cases_and_extension_counterexamples(self):
        expected = [[4, None, None, None], [10, None, None, None], [14, None, None, None],
                    [8, 14, 20, 26], [21, None, None, None], [20, None, None, None]]
        for item, spec, costs in zip(self.data["extension"], self.checks["candidates"],
                                     expected, strict=True):
            rule = exact.expand(spec)
            self.assertEqual(item["rule"], rule)
            self.assertEqual([case["maximum"] for case in item["panels"]], costs)
            for case in item["panels"]:
                if case["maximum"] is None:
                    indexed.cycle(rule, case["cycle"], case["n"], case["k"])
                else:
                    self.assertEqual(exact.evaluate(rule, case["n"], case["k"]), case)

    def test_labels_remain_separate(self):
        rule = self.data["extension"][1]["rule"]
        self.assertEqual(len(rule), 20)
        for a, r in product((1, 2), (0, 1)):
            self.assertEqual(max(ranks(rule, (a, 3-a), r).values()), 10)
        with self.assertRaisesRegex(ValueError, "cycle"):
            exact.worst_word(rule, 4, 3)

    def test_formula_matches_archive(self):
        variables, clauses = order.formula()
        self.assertEqual((variables, len(clauses)), (1272, 19472))
        self.assertEqual(sha256(order.dimacs(variables, clauses)).hexdigest(),
                         self.checks["formula_sha256"])
        self.assertEqual(sha256(order.PROOF.read_bytes()).hexdigest(), self.checks["proof_sha256"])
        self.assertEqual(self.data["order"]["hints"], 2268638)

    def test_check_two_lemmas_and_bad_hints(self):
        clauses = [[1], [-1, 2], [-2]]
        valid = ["4 2 0 1 2 0", "5 0 4 3 0"]
        self.assertEqual(order.checker(2, clauses, valid), (2, 4))
        for lines in ([], valid[:-1], valid+[valid[1]], ["4 0 2 1 3 0"], ["4 0 1 2 0"],
                      ["4 0 0"], ["4 0 1 4 0"], ["5 0 1 2 3 0"], ["4 -3 0 1 0"],
                      ["4 -1 1 0 1 0"], ["4 0 1 2 3 2 0"], ["4 0 -1 2 3 0"]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                order.checker(2, clauses, lines)

    def test_decoder_symmetry_costs_on_two_representatives(self):
        for row in self.data["scan"]["survivors"][::79]:
            rule = row["rule"]
            # Exchange the goals and relabel by r. The two labels remain represented.
            twin = [rule[i ^ 1] for i in range(12)]
            self.assertEqual(indexed.costs(twin), row["costs"])
            # Simultaneously complement all read and written local bits.
            reverse = [rule[i ^ 2] ^ 2 for i in range(12)]
            self.assertEqual(indexed.costs(reverse), row["costs"])
