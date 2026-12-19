"""Certificates against unknown start states and unrestricted success branches."""
from copy import deepcopy
from pathlib import Path
import unittest

from local_self_modeling import anonymous_suffix as suffix
from local_self_modeling.anonymous_capacity import strikes
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_suffix as indexed


class SuffixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"results/anonymous-suffix.json.gz"
        cls.data = read_validation(path)["result"]

    def test_thresholds(self):
        costs = {(p["n"], p["k"]): p["maximum"] for p in self.data["upper"]}
        lower = {(p["n"], p["k"]): p["ceiling"]+1 for p in self.data["lower"]}
        for pair in ((3, 2), (4, 2), (3, 3), (4, 3), (4, 4), (5, 3), (6, 3)):
            self.assertEqual(lower[pair], costs[pair])
        self.assertEqual([costs[n, 2] for n in (2, 3, 4)], [4, 7, 8])
        self.assertEqual(costs[3, 3], 7)
        self.assertEqual(costs[4, 4], 9)

    def test_no_body_count_compression_in_verifier(self):
        for p in self.data["lower"][:4]:
            shortest, longest, count = indexed.refutation(p)
            n, k = p["n"], p["k"]
            self.assertEqual(count, 2*(2**k-2)*2**(2*n-k))
            self.assertGreaterEqual(shortest, p["ceiling"]+1)
            self.assertLessEqual(longest, p["ceiling"]+p["lookahead"])

    def test_extract_with_fresh_history_on_every_edge(self):
        certificate = suffix.obstruction(3, 2, 6, 8)
        self.assertEqual(certificate, self.data["lower"][0])
        self.assertEqual(indexed.refutation(certificate)[:2], (7, 11))

    def test_insufficient_search_is_inconclusive(self):
        with self.assertRaisesRegex(ValueError, "inconclusive"):
            suffix.obstruction(3, 2, 6, 1)
        with self.assertRaisesRegex(ValueError, "inconclusive"):
            suffix.obstruction(2, 2, 4, 4)

    def test_truncated_or_cyclic_dag(self):
        for index in (0, -1):
            bad = deepcopy(self.data["lower"][0])
            bad["nodes"][index][1] = bad["root"]
            with self.assertRaises(ValueError):
                indexed.refutation(bad)
        bad = deepcopy(self.data["lower"][0])
        bad["nodes"][-1][1] = 0
        with self.assertRaises(ValueError):
            indexed.refutation(bad)

    def test_upper_rechecks_indexed_transitions(self):
        for case in self.data["upper"][:3]:
            indexed.check_machine(case)
        broken = deepcopy(self.data["upper"][1])
        broken["rule"][0] = 0
        with self.assertRaises(ValueError):
            indexed.check_machine(broken)

    def test_lifted_word_and_cycle_rejection(self):
        for k in range(2, 6):
            n = 2*k-1
            record = suffix.worst_word(strikes(k), n, k)
            self.assertEqual(record["maximum"], n+2*k)
            self.assertEqual(len(record["witness"]["word"]), record["maximum"])
        with self.assertRaisesRegex(ValueError, "cycle"):
            suffix.worst_word([0]*4, 2, 2)
