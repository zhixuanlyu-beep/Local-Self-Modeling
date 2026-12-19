"""Both boundary choices, arbitrary clocks, exact costs and ablations."""
from copy import deepcopy
from pathlib import Path
import unittest

from local_self_modeling import anonymous_overlap_law as phase
from local_self_modeling.anonymous_capacity import ranks
from local_self_modeling.anonymous_exact import expand
from local_self_modeling.anonymous_ramp import depths
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_overlap as independent


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"results/anonymous-overlap-law.json.gz"
        cls.rows = read_validation(path)["result"]["rows"]

    def test_exact_costs_both_relations(self):
        for n in range(2, 10):
            for limit in range(1, n):
                digits = phase.slots(n, limit)
                self.assertEqual(digits, independent.rebuild(n, limit, "threshold"))
                self.assertEqual(len(digits), 16*n*(n+1))
                for r in (0, 1):
                    bound = phase.cost(n, limit)
                    self.assertEqual(max(depths(digits, n, r)), bound)
                    self.assertEqual(independent.longest(n, digits, r), bound)

    def test_boundary_decisions(self):
        for n in range(2, 27):
            for limit in range(1, n):
                for keep in (True, False):
                    goals = phase.goals(n, limit, keep)
                    state = (0, 1, 1, 0, 0)
                    e = 0
                    for j, g in enumerate(goals):
                        if j == 2*n-1:
                            self.assertEqual(state[:4], (1, 1, 1, n-1))
                            self.assertEqual(state[4], -limit+g-int(not keep))
                        d, f, state = phase.update(n, limit, "threshold", state, g)
                        marker = e+2*d-1
                        self.assertTrue(0 <= marker <= n)
                        if f:
                            e = marker
                        if j == 2*n-1:
                            self.assertEqual(state[1] == 1, keep)
                    self.assertEqual(e, n if keep else 0)
                    self.assertEqual(len(goals), 2*n-1+(limit if keep else n-limit))

    def test_actual_label_populations(self):
        for n in range(2, 6):
            rule = expand(dict(slots=phase.slots(n)))
            for k in range(2, n+1):
                for r in (0, 1):
                    for a in range(1, k):
                        bins = (a, k-a, 0, n-k)
                        values = ranks(rule, bins, r)
                        self.assertNotIn(None, values.values())
                        self.assertLessEqual(max(values.values()), phase.cost(n))
                        if n == k:
                            self.assertEqual(max(values.values()), phase.cost(n))

    def test_ablation_peaks(self):
        record = {(r["mode"], r["limit"]): len(r["paths"][0][0]["word"])
                  for r in self.rows if r["n"] == 10}
        self.assertEqual([record[m, 5] for m in phase.MODES], [24, 25, 29, 29])
        for n in range(2, 50):
            self.assertEqual(phase.arithmetic(n), independent.inequalities(n))
            self.assertEqual(phase.cost(n), (5*n-1)//2)
            self.assertEqual(phase.cost(n, n//2), phase.cost(n))

    def test_negative_controls(self):
        for n, limit in [(1, 1), (3, 3), (4, 0), (4, 1.5)]:
            with self.assertRaises(ValueError):
                phase.slots(n, limit)
        for key in ("states", "digest", "word"):
            corrupt = deepcopy(self.rows[0])
            if key == "word":
                corrupt["paths"][0][0]["word"].pop()
            else:
                corrupt[key] = 0
            with self.assertRaises(ValueError):
                independent.check(corrupt)
