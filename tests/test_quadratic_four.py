from collections import Counter
from itertools import combinations
import unittest

from local_self_modeling import quadratic_four as proof
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.validation import read_validation


class QuadraticCertificateTests(unittest.TestCase):
    def test_breakpoint(self):
        values = [proof.worst_cost(k) for k in range(16)]
        self.assertEqual(values[:10], [0, 15, 30, 45, 60, 75, 90, 105, 119, 132])
        self.assertEqual([b - a for a, b in zip(values, values[1:])], [15]*7 + [14] + [13]*7)
        for bad in (False, -1, 3.5):
            with self.assertRaises(ValueError):
                proof.worst_cost(bad)

    def test_exhaustive_graph(self):
        data = read_validation(proof.ARCHIVE)
        _, counts = proof.verified_graph(data)
        self.assertEqual(counts["states"], 988)
        self.assertEqual(counts["accepted_cosets"], 422937)
        self.assertEqual(counts["excluded_cosets"], 75874)
        self.assertEqual(data["values"][0], [[15, 14, 15]])

    def test_reject_incomplete_coverage_and_bad_relabeling(self):
        layers = read_validation(proof.ARCHIVE)["layers"]
        root = layers[0][0]
        proof.verify_edges(root, layers[1], Counter())
        saved = root[2].pop()
        with self.assertRaises(EvidenceError):
            proof.verify_edges(root, layers[1], Counter())
        root[2].append(saved)
        root[2][0][1] = (root[2][0][1] + 1) % 3
        with self.assertRaises(EvidenceError):
            proof.verify_edges(root, layers[1], Counter())

    def test_reject_false_exclusion(self):
        layers = read_validation(proof.ARCHIVE)["layers"]
        state = layers[-2][0]
        state[2][0] = state[2][0][:1]
        with self.assertRaises(EvidenceError):
            proof.verify_edges(state, layers[-1], Counter())

    def test_balanced_subspace_search_against_direct_enumeration(self):
        for dimension in (1, 2, 3):
            candidates = [set(proof.span(rows)) - {0}
                          for rows in combinations(range(1, 8), dimension)
                          if len(proof.echelon(rows)) == dimension]
            for mask in range(128):
                available = {v for v in range(1, 8) if (mask >> (v - 1)) & 1}
                self.assertEqual(proof.has_subspace(available, dimension),
                                 any(s <= available for s in candidates))
