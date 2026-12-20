import io
from itertools import product
import unittest

from local_self_modeling import anonymous_memory_cost as cost
from local_self_modeling.anonymous_exact import expand, evaluate
from local_self_modeling.anonymous_general_extension import normalize
from local_self_modeling.validation import read_json
from scripts import audit_anonymous_general as physical
from scripts import audit_anonymous_memory_cost as independent


class MemoryCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = read_json(cost.CHECKS.read_bytes())
        cls.tables = cls.spec["tables"]

    def test_independent_dimacs(self):
        primary, other = io.BytesIO(), io.BytesIO()
        data = cost.generate(primary)
        self.assertEqual(data, independent.independent(output=other))
        self.assertEqual(data, self.spec["cases"][0]["formula"])
        self.assertEqual(primary.getvalue(), other.getvalue())
        self.assertEqual(primary.getvalue().count(b"\n"), 43657)
        with self.assertRaises(ValueError):
            next(cost.clauses(4, 9))
        with self.assertRaises(ValueError):
            next(cost.clauses(5, 0))

    def test_positive_controls_at_the_boundary(self):
        six = expand(dict(slots=self.tables["six_slots"]))
        for table, maximum in ((self.tables["five"], 10), (six, 8)):
            self.assertGreater(cost.check_positive(table, maximum), 1000)
            with self.assertRaisesRegex(ValueError, "violates"):
                cost.check_positive(table, maximum-1)
            self.assertEqual(physical.indexed(table, 3, 3), maximum)

    def test_goal_exchange(self):
        table = self.tables["five"]
        other = [table[i ^ 1] for i in range(20)]
        self.assertEqual(normalize(other)[0], 1)
        self.assertEqual(physical.indexed(other, 3, 3), 10)
        for z, g, r in product(range(2), repeat=3):
            self.assertEqual(z ^ (r*(1-g)), (z ^ r) ^ (r*g))
        with self.assertRaisesRegex(ValueError, "sign zero"):
            cost.check_positive(other, 10)

    def test_full_indexed_worlds(self):
        for item in cost.controls(self.tables):
            physical.witness(item)
            self.assertEqual(physical.indexed(item["rule"], item["n"], item["k"]), item["maximum"])

    def test_six_cycle_and_optimal_upper(self):
        table = self.tables["six_slots"]
        q, visited = 0, []
        while q not in visited:
            visited.append(q)
            self.assertEqual(table[2*q]//4, table[2*q+1]//4)
            q = table[2*q]//4
        self.assertEqual(visited, [0, 2, 4, 1, 3, 5])
        self.assertEqual(q, 0)
        slots = self.tables["seven_mistakes"]
        rule = independent.orientation(slots)
        self.assertEqual(len(rule), 96)
        self.assertEqual(evaluate(rule, 3, 3)["maximum"], 7)
