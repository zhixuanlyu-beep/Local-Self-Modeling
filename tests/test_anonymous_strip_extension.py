"""The decoder signs, the restricted-body boundary and the orientation condition."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling.anonymous_capacity import ranks
from local_self_modeling.anonymous_exact import expand
from local_self_modeling.anonymous_ramp import slots
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_strip as audit


class StripExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"results/anonymous-strip-extension.json.gz"
        cls.data = read_validation(path)["result"]

    def test_domain_and_no_survivors(self):
        self.assertEqual(self.data["normalized"], 2*9**4*18**6)
        rows = self.data["scans"]
        self.assertEqual([row["sign"] for row in rows], [0, 1])
        self.assertEqual([row["prefixes"][-2:] for row in rows],
                         [[12_957_362, 0], [12_892_610, 0]])
        for row in rows:
            self.assertTrue(all(after <= tries for after, tries in
                                zip(row["prefixes"][1:], row["pairs"], strict=True)))

    def test_upper_panels_and_counterexample(self):
        audit.check_panels(self.data["panels"])
        for row in self.data["panels"]:
            n, k, t = row["n"], row["k"], row["rule"]
            worst = []
            for a, c, r in product(range(1, k), range(n-k+1), (0, 1)):
                values = ranks(t, (a, k-a, c, n-k-c), r)
                worst.append(None if None in values.values() else max(values.values()))
            if row["maximum"] is None:
                self.assertIn(None, worst)
            else:
                self.assertNotIn(None, worst)
                self.assertEqual(max(worst), row["maximum"])

    def test_changing_local_read_or_successor_is_outside_class(self):
        for bit in (1, 2, 4):
            rows = deepcopy(self.data["panels"])
            rows[0]["rule"][0] ^= bit
            with self.assertRaisesRegex(ValueError, "orientation"):
                audit.check_panels(rows)

    def test_full_goal_bound_is_one_way(self):
        # The six-state ramp works on four representatives. A fifth body
        # with restricted access cannot be simulated by deleting one goal.
        t = expand(dict(slots=slots(4)))
        self.assertNotIn(None, ranks(t, (1, 3), 0).values())
        self.assertIn(None, ranks(t, (1, 3, 0, 1), 0).values())
