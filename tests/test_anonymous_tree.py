"""Check the trusted-history game, compressed counts and adversary policies."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling import anonymous_tree as tree
from local_self_modeling import anonymous_credit as credit
from local_self_modeling.anonymous_capacity import replay
from local_self_modeling.anonymous_memory import random_table
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_tree as external


class HistoryTests(unittest.TestCase):
    def test_threshold_both_sides(self):
        for n in range(2, 6):
            for k in range(2, n+1):
                self.assertEqual(tree.game(n, k)[-1], external.indexed(n, k))
        for k in (2, 3, 4):
            self.assertEqual(tree.game(2*k, k, True)[-1], 4*k)
            self.assertEqual(tree.bound(2*k, k), 4*k-1)

    def test_alternating_runs(self):
        for n in (2, 4, 17):
            for q, seed in product((1, 5, 12), range(10)):
                rule = random_table(q, seed)
                result = tree.alternating(rule, q-1, n)
                self.assertEqual(len(result["word"]), 2*n)
                replay(rule, result["relation"], result["z"], q-1, result["local"], result["word"])
                external.check_alternating(dict(rule=rule, **result))

    def test_tie_policy_upper(self):
        for k in (2, 3, 4):
            for n in (2*k-1, 2*k, 2*k+1):
                panel = tree.all_starts(n, k)
                self.assertEqual(max(row[3] for row in panel["cells"]), tree.bound(n, k))

    def test_contradiction_and_last_other_label(self):
        # Two failures at m=1, goal one infer the same class under inversion.
        q = tree.START
        for m, g in ((1, 1), (1, 0), (0, 0), (1, 1)):
            q, _ = tree.repair(4, 2, q, m, g)
        self.assertEqual(q[0], 4)
        # With both labels seen, preserve the sign of the other label.
        self.assertEqual(tree.repair(4, 2, (4, 2, 1, 1), 1, 1), (1, 0))
        # With only one and k goal-one errors, switch immediately.
        self.assertEqual(tree.repair(4, 2, (3, 1, -1, 1), 1, 1), (1, 0))
        self.assertEqual(tree.repair(4, 2, (4, 1, 1, -1), 1, 1), (0, 1))

    def test_all_compressed_label_histories(self):
        for size in range(1, 6):
            for k in range(1, size+1):
                self.assertGreater(credit.check_sufficient_statistic(size, k), 0)

    def test_peak_must_not_be_forgotten(self):
        w = (0,)*5
        for _ in range(2):
            w = credit.update(w, 0, 1, 1)
        for _ in range(2):
            w = credit.update(w, 1, 0, 0)
        self.assertEqual(w, (2, 0, 0, 0, 2))
        self.assertFalse(credit.possible(w, 2, 1))

    def test_adversary_damage(self):
        archive = Path(__file__).resolve().parents[1]/"results/anonymous-tree.json.gz"
        proof = read_validation(archive)["result"]["strategies"][1]
        self.assertEqual(credit.validate(proof), external.check_policy(proof))
        for field, value in (("depth", 7), ("nodes", 0), ("exceptions", [])):
            faulty = deepcopy(proof)
            faulty[field] = value
            with self.assertRaises(ValueError):
                external.check_policy(faulty)

    def test_invalid_coverage(self):
        for n, k in ((1, 1), (3, 4), (8, 0)):
            with self.assertRaises(ValueError):
                tree.bound(n, k)
