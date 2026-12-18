from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling.mistake_memory import edges, longest
from local_self_modeling.stationary_mistakes import (
    delay_witness, errors, oriented, rank, simultaneous,
)
from local_self_modeling.validation import read_validation
from scripts import audit_stationary_mistakes as independent


class MistakeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "results/stationary-mistakes.json.gz"
        cls.data = read_validation(path)["result"]

    def test_repetitions_can_delay_fair_recovery(self):
        for length in (1, 7, 1024):
            row = delay_witness(length)
            self.assertEqual((row["mistakes"], row["delayed"], row["recovered"]), (2*length, 4, 8))

    def test_refuted_two_body_prediction(self):
        blank, arbitrary = self.data["records"][0]["profiles"][2]
        self.assertEqual((blank["finite"], arbitrary["finite"]), (72, 8))
        self.assertEqual((blank["minimum"], arbitrary["minimum"]), (9, 19))
        self.assertEqual((blank["example"], arbitrary["example"]), (24942, 48062))
        self.assertEqual([p["finite"] for p in self.data["records"][1]["profiles"][2]], [0, 0])

    def test_cycles_cover_every_rule_and_reject_a_bad_certificate(self):
        live = set(range(65536))
        for stage, remaining in zip(self.data["obstructions"], (72, 0)):
            independent.lasso(stage, live)
            self.assertEqual(len(live), remaining)
        faulty = deepcopy(self.data["obstructions"][0])
        faulty["certificates"][0][4] = []
        with self.assertRaises(ValueError):
            independent.lasso(faulty, set(range(65536)))

    def test_oriented_rule_and_old_rule(self):
        self.assertEqual([oriented(i) for i in range(2)], [26985, 38505])
        for z, r in product(((0, 1), (1, 0)), (0, 1)):
            zero, all_starts = simultaneous(errors(z, r))
            self.assertEqual((rank(zero, oriented(r)), rank(all_starts, oriented(r))), (3, 5))
            self.assertIsNone(rank(zero, 43625))

    def test_known_relation_tight_path(self):
        # Begin with all E wrong and only D00 calibrated. Correct a class-one
        # encoder, calibrate D10, correct all other E, then both auxiliary D.
        for n, r in product((2, 3, 4, 9), (0, 1)):
            z = (0,)+(1,)*(n-1)
            table = [1-t for t in z]+[0, 1-r, 0, r]
            graph = errors(z, r)
            s = independent.integer(table)
            word = [1, 1, 0]+list(range(2, n))+[n, n+1]
            for i in word:
                d, choices = next((d, targets) for label, d, targets in graph[s] if label == i)
                s = choices[(oriented(r) >> (2*d)) % 4]
            self.assertEqual(len(word), n+3)
            self.assertEqual(graph[s], [])

    def test_projected_height_certificates(self):
        for case in self.data["projection"]:
            independent.check_control(case, 2, 2, True, 2, True)
        modified = deepcopy(self.data["projection"][0])
        modified["heights"][9] += 1
        with self.assertRaises(ValueError):
            independent.check_control(modified, 2, 2, True, 2, True)

    def test_two_bit_bound_extends_without_touching_extra_bodies(self):
        for n in (2, 3, 4, 6):
            z = [0, 1]+[0]*(n-2)
            graph = edges(z, 0, 2, True)
            s = independent.integer([1, 0]+[1]*(n-2)+[1, 0, 0, 0])
            word = [n+1, 1, n+1, n, 0, 0, n+1, n+1, 1, n, n+1]+list(range(2, n))
            for i in word:
                s = dict(graph[s])[i]
            self.assertEqual(len(word), n+9)
            self.assertEqual(graph[s], [])
            self.assertEqual(longest(graph)["maximum"], n+9)

    def test_two_bit_limitations(self):
        simple = edges((0, 1), 0, 1, True)
        s = dict(simple[0])[3]
        self.assertEqual(dict(simple[s])[2], 0)
        third = edges((0, 1, 0), 0, 2, True, 3)
        s = 163
        for i in (4, 3, 4, 4, 5, 4):
            s = dict(third[s])[i]
        self.assertEqual(s, 163)
        self.assertEqual([p["maximum"] for p in self.data["memory"]["counter"]], [13, 16, 17])
