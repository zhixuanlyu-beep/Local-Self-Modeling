"""Independent costs, memory tradeoffs and two failure mechanisms."""
from copy import deepcopy
from pathlib import Path
import unittest

from local_self_modeling import anonymous_ramp as ramp
from local_self_modeling.anonymous_capacity import ranks
from local_self_modeling.anonymous_exact import expand
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_ramp as audit


class RampTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"results/anonymous-ramp.json.gz"
        cls.rows = read_validation(path)["result"]["panels"]

    def test_size_and_examples(self):
        for k in range(2, 201):
            self.assertEqual(len(ramp.controller(k))//2, (3*k+1)//2)
        seed = [10, 4, 2, 15, 1, 1, 18, 23, 18, 2, 26, 31, 18, 18, 11, 31]
        # Search numbering -> S, G, H, C0..2, D1..2. Check every input and target.
        rename = [0, 3, 1, 4, 6, 5, 7, 2]
        actual = ramp.slots(5)
        for index, value in enumerate(seed):
            q, g = divmod(index, 2)
            self.assertEqual(actual[2*rename[q]+g], 4*rename[value//4]+value % 4)
        self.assertEqual([ramp.costs(k) for k in range(4, 9)],
                         [(16, 18), (27, 25), (34, 35), (49, 45), (58, 58)])

    def test_costs_with_both_labels_exposed(self):
        for k in range(4, 10):
            rule = expand(dict(slots=ramp.controller(k)))
            for r, target in enumerate(ramp.costs(k)):
                for zeros in range(1, k):
                    self.assertEqual(max(ranks(rule, (zeros, k-zeros), r).values()), target)

    def test_archived_indexed_paths(self):
        self.assertEqual([row["k"] for row in self.rows], list(range(4, 129)))
        for row in self.rows[::10]:
            k = row["k"]
            a = (k+1)//2
            for r, w in enumerate(row["maxima"]):
                size = audit.check_word(audit.table_for(k, a), k, r, w)
                self.assertEqual(size, ramp.costs(k)[r])
            self.assertEqual(tuple(ramp.bad_cycles(k)), (row["early"], row["extra"]))

    def test_return_identities(self):
        for k in range(4, 30):
            a = (k+1)//2
            for r in (0, 1):
                at_s = ramp.depths(ramp.slots(k), k, r)[:k+1]
                self.assertEqual(at_s[0], r)
                for e in range(1, k+1):
                    cost = 2*min(a, k-e+1)
                    if r:
                        cost = 2 if e == k else (2*e if e < a else k+1)
                    self.assertEqual(at_s[e]-at_s[e-1], cost)

    def test_forward_cutoff_is_necessary_and_sufficient_in_this_family(self):
        for k in range(4, 16):
            for free in range(k-1):
                table = ramp.slots(k, free)
                if free <= k//2-2:
                    for r in (0, 1):
                        self.assertGreater(max(ramp.depths(table, k, r)), 0)
                else:
                    with self.assertRaisesRegex(ValueError, "cycle"):
                        ramp.depths(table, k, 1)

    def test_extra_body_breaks_both_parities(self):
        for k in (4, 5, 8, 9):
            rule = expand(dict(slots=ramp.controller(k)))
            self.assertIn(None, ranks(rule, (1, k-1, 0, 1), 0).values())
            case = deepcopy(self.rows[k-4]["extra"])
            i = case["word"].index(2*k)
            case["word"][i] += 1
            with self.assertRaisesRegex(ValueError, "body access"):
                audit.check_word(audit.table_for(k, (k+1)//2), k, 0, case, True, True)

    def test_invalid_parameters(self):
        for k in (-1, 1, 2.5, True):
            with self.assertRaises(ValueError):
                ramp.controller(k)
        for free in (-1, 4, "2"):
            with self.assertRaises(ValueError):
                ramp.slots(5, free)
        with self.assertRaises(ValueError):
            ramp.costs(3)
