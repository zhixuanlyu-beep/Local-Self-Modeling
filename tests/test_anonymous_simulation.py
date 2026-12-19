"""Simulation is about worst errors, with a specific reset quantifier."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling import anonymous_simulation as sim
from local_self_modeling.anonymous_capacity import from_blank, ranks, strikes
from local_self_modeling.anonymous_exact import expand
from local_self_modeling.anonymous_ramp import controller, depths, steps
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_simulation as audit


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"results/anonymous-simulation.json.gz"
        cls.data = read_validation(path)["result"]

    def test_decision_table(self):
        for rule in (strikes(3), sim.trusted(4, 2), from_blank()):
            slots = sim.project(rule)
            raw = expand(dict(slots=slots))
            for q, v, m, g in product(range(len(rule)//4), range(2), range(2), range(2)):
                d = rule[4*q+2*v+g]
                a, b = d & 1, (d >> 1) & 1
                p = 2*q+v
                edit = raw[4*p+2*m+g]
                self.assertEqual((edit & 1, (edit >> 1) & 1, edit >> 2),
                                 (m ^ v ^ a, m ^ v ^ b, 2*(d >> 2)+b))
        for bad in ([], [1], [4, 0, 0, 0], [-1]*4, [False]*4):
            with self.assertRaises(ValueError):
                sim.project(bad)

    def test_lift_longest_goal_strings(self):
        for n in range(2, 13):
            slots = controller(n)
            original = expand(dict(slots=slots))
            projected = sim.project(original)
            for r in (0, 1):
                values = depths(projected, n, r)
                self.assertEqual(max(values), max(depths(slots, n, r)))
                start = s = values.index(max(values))
                goals = []
                while values[s]:
                    g, s = next((g, t) for g, t in steps(projected, n, r, s)
                                if values[s] == values[t]+1)
                    goals.append(g)
                p, e = divmod(start, n+1)
                lifted = sim.lift(original, n, r, p, e, goals)
                self.assertEqual(len(lifted["word"]), max(values))
                self.assertEqual(lifted["final"][0], s//(n+1)//2)

    def test_arbitrary_starts_pruning(self):
        # Holding the local bit in every slot would leave all v=1 nodes unreachable.
        self.assertEqual(sim.accessible(sim.project([0, 0, 2, 2])), ([0], [0, 0]))
        rule = sim.trusted(4, 2)
        slots = sim.project(rule)
        names, reduced = sim.accessible(slots)
        self.assertTrue(set(range(0, 100, 2)) <= set(names))
        for j, target in enumerate(reduced):
            old = slots[2*names[j//2]+j % 2]
            self.assertEqual((names[target//4], target % 4), divmod(old, 4))
        for n in range(2, 21, 2):
            for e in range(1, n, 2):
                z, x = sim.canonical(n, 1, e)
                self.assertEqual(sum(x), n//2+1)
                for d in (-1, 1):
                    zz, before = sim.canonical(n, 0, e+d)
                    self.assertEqual(z, zz)
                    self.assertEqual(sum(before), n//2)
                    self.assertEqual(sum(a != b for a, b in zip(x, before)), 1)

    def test_trusted_histories(self):
        for n, row in enumerate(self.data["trusted"], 2):
            audit.check_trusted(n, row)
            self.assertEqual(len(row["word"]), 2*n)
        for n in range(2, 9):
            rule = sim.trusted(n, n)
            for r in (0, 1):
                for a in range(1, n):
                    graph = ranks(rule, (a, n-a), r)
                    self.assertLessEqual(max(v for key, v in graph.items() if key[0] == 0), 2*n)

    def test_counterexample_and_tampering(self):
        row = self.data["restricted"]
        audit.restricted(row)
        for key in ("loop", "prefix", "costs", "slots"):
            corrupt = deepcopy(row)
            corrupt[key][0] ^= 1
            with self.assertRaises(ValueError):
                audit.restricted(corrupt)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            sim.lift([0, 0, 3, 3], 3, 0, 0, 0, [0])

    def test_strict_gains(self):
        result = self.data["comparison"]
        self.assertEqual((result["tables"], result["starts"]), (4872, 175392))
        self.assertEqual(sum(z for x, y, z in result["worst"] if y < x), 2512)
        self.assertTrue(all(y <= x for x, y, z in result["worst"]))
