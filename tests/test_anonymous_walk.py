"""Signed walks, alternative starts, and physical upper and lower witnesses."""
from copy import deepcopy
from itertools import product
from math import gcd
from pathlib import Path
import unittest

from local_self_modeling import anonymous_walk as walk
from local_self_modeling.anonymous_exact import expand
from local_self_modeling.anonymous_faults import one_sided
from local_self_modeling.validation import read_validation
from scripts.audit_anonymous_walk import physical, upper


class WalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"results/anonymous-walk.json.gz"
        cls.data = read_validation(path)["result"]

    def test_crossing_cycle_removes_two_private_edges(self):
        graph = [1, 2, 2, 0, 0, 1]
        weights = [1, -1]*3
        a, b = walk.reduce_pair(graph, weights, [0, 2, 4], [1, 5, 3])
        self.assertFalse(b)
        self.assertEqual(len(a), 2)
        self.assertEqual(walk.drift(weights, a), 0)

    def test_disjoint_cycles_and_intermediate_return(self):
        graph = [0, 1, 0, 1]
        a, b = walk.reduce_pair(graph, [1, 1, -1, -1], [0], [3])
        self.assertFalse(b)
        self.assertEqual(set(a), {1, 2})

    def test_every_weight_assignment_on_small_shared_paths(self):
        count, ties = 0, 0
        for u, v, shared in product(range(1, 4), range(1, 4), range(3)):
            tail = list(range(u+v, u+v+shared))
            up, down = list(range(u))+tail, list(range(u, u+v))+tail
            for w in product((-1, 0, 1), repeat=u+v+shared):
                a, b = walk.drift(w, up), -walk.drift(w, down)
                if min(a, b) <= 0:
                    continue
                d = gcd(a, b)
                period = walk.interleave(w, up, down)
                levels = [0]
                for i in period:
                    levels.append(levels[-1]+w[i])
                self.assertEqual(levels[-1], 0)
                self.assertEqual(len(period)*d, b*len(up)+a*len(down))
                used = max(levels)-min(levels)+w.count(0)
                self.assertLessEqual(used, len(w)-d)
                count += 1
                ties += used == len(w)-d
        self.assertGreater(count, 1000)
        self.assertGreater(ties, 10)

    def test_extreme_initial_paths(self):
        for n in (2, 3, 8, 20):
            rule = [2*min(i+1, 2*n-1)+i % 2 for i in range(2*n) for _ in range(2)]
            case = walk.witness(rule, 0)
            self.assertEqual(case["shape"]["tie"], "reuse")
            self.assertEqual((len(case["z"]), sum(case["local"])), (2*n-1, n-1))
            physical(rule, case, False)
            rule[1] = 0
            case = walk.witness(rule, 0)
            self.assertEqual(case["shape"]["tie"], "early-loop")
            physical(rule, case, False)

    def test_single_state_and_counter_saturation(self):
        for t in product(range(4), repeat=4):
            physical(t, walk.witness(t, 0), False)
        for n in range(2, 14):
            rule = one_sided(n-2)
            case = walk.witness(rule, 0)
            self.assertEqual(sum(case["local"]), n-1)
            physical(rule, case, False)

    def test_all_orientation_tie_corrections(self):
        for slots, kind in (([7, 3, 3, 1], "rotate"), ([6, 5, 6, 4], "reuse"),
                            ([2, 6, 4, 7], "self-flip"), ([6, 1, 4, 7], "early-loop")):
            rule = expand(dict(slots=slots))
            case = walk.witness(rule, 0, strip=True, blank=True)
            self.assertEqual(case["shape"]["tie"], kind)
            self.assertEqual(case["local"], [0, 0])
            physical(rule, case, True)

    def test_all_two_state_orientation_tables_from_blank(self):
        for slots in product(range(8), repeat=4):
            rule = expand(dict(slots=slots))
            physical(rule, walk.witness(rule, 0, True, True), True)

    def test_upper_and_extra_representative(self):
        for n, k in ((2, 2), (4, 3), (8, 8), (10, 7)):
            upper(walk.trusted_cost(n, k))
            rule = walk.trusted_strip(k)
            case = walk.witness(rule, 0, True, True)
            self.assertEqual(len(case["z"]), k+1)
            physical(rule, case, True)

    def test_tamper_and_invalid_inputs(self):
        rule = one_sided(2)
        for invalid in ([], [0], [4]*4):
            with self.assertRaises(ValueError):
                walk.witness(invalid, 0)
        with self.assertRaises(ValueError):
            walk.witness(rule, -1)
        with self.assertRaises(ValueError):
            walk.witness(rule, 0, strip=True)
        with self.assertRaises(ValueError):
            walk.witness(rule, 0, blank=True)
        case = walk.witness(rule, 0)
        for key, value in (("local", [1]*len(case["z"])), ("cycle", []), ("prefix", [[-1, 0]])):
            bad = dict(case)
            bad[key] = value
            with self.assertRaises(ValueError):
                physical(rule, bad, False)
        bad = deepcopy(case)
        bad["shape"]["span"] += 1
        with self.assertRaises(ValueError):
            physical(rule, bad, False)

    def test_scan_counts(self):
        self.assertEqual(self.data["counts"]["general"], 15092)
        self.assertEqual(self.data["counts"]["orientation"], 172)
        scan = self.data["damage_scan"]
        self.assertEqual([(n, t, b, c) for n, t, b, c, _ in scan if c],
                         [(2, 0, 0, 80), (3, 0, 0, 80)])
