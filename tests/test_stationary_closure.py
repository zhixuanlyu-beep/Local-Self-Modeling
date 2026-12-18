from pathlib import Path
from itertools import product
import unittest

from local_self_modeling import stationary_closure as closure
from local_self_modeling.validation import read_validation
from scripts import audit_stationary_closure as independent


class ClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "results/stationary-closure.json.gz"
        cls.archive = read_validation(path)
        cls.data = cls.archive["result"]

    def test_independent_replay(self):
        self.assertEqual(independent.audit(self.archive, independent.PROTOCOL.read_bytes()),
                         (4096, 98304))

    def test_pinned_spot_contexts(self):
        contexts, bodies = set(), set()
        for args in closure.sample_inputs():
            row = self.data["rows"][closure.DOMAIN.index(args)]
            bits = row[1]
            contexts.add(tuple(bits[k] for k in (10, 11, 12, 21)))
            bodies.add(args[1])
            self.assertEqual(closure.spec(*args), bits)
        self.assertEqual(contexts, set(product(range(2), repeat=4)))
        self.assertEqual(bodies, set(range(4)))

    def test_exact_composition_from_native_packets(self):
        rows = self.data["rows"]
        self.assertEqual(closure.resource_counts(rows), [[[89, 89, 70, 800, 12], 4096]])
        for case, effect in zip(self.data["recovery"], closure.COVERED):
            self.assertEqual(case, closure.recovery(rows, effect))
            self.assertEqual(len(case["terminal"]), 2)
            self.assertEqual(case["ranks"][0], 2)
            self.assertEqual(max(case["ranks"]), 5)

    def test_hypothetical_corruption(self):
        rows = list(self.data["rows"])
        key, bits, steps = rows[0]
        for altered in ([key, bits, [0]*5], [[9, 0, 1, 1], bits, steps],
                        [key, bits[:-1], steps], [key, bits[:21]+[1, 0, 0], steps]):
            rows[0] = altered
            with self.assertRaises(ValueError):
                independent.audit_rows(rows, mutate=False)
        with self.assertRaises(ValueError):
            independent.audit_rows(rows[:-1], mutate=False)

    def test_nonconverging_graph_keeps_unbounded_ranks(self):
        # State 1 can avoid state 0 forever, state 2 cannot. A label may repeat.
        relation = closure.block_relation([[0, 0], [1, 1], [2, 0]])
        self.assertEqual(closure.ranks(relation, {0}), [0, None, 1])

    def test_every_backward_mask_matches_first_completion(self):
        edges = [[0, 1], [0, 2], [2, 2]]
        # From 0, use label 0 then 1 to end at 1, or 1 ... 0 to end at 0 or 2.
        self.assertEqual(closure.block_relation(edges), [1, 3, 7])
