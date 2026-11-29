import unittest

from local_self_modeling.attribution_invariants_study import correlated_cases, subset_checks


class AttributionInvariantTests(unittest.TestCase):
    def test_retained_total_works_even_if_both_coordinates_can_change(self):
        cases = correlated_cases({"fixture_frontier": [[0, 1, 2], [1, 2, 1]]})
        self.assertIn("11", cases["same_total"]["relation"]["00"])
        for key in ("same_total", "inverted_total"):
            row = cases[key]["frontier"][1]
            self.assertFalse(row["old_body_required"])
            self.assertFalse(row["old_environment_required"])

    def test_pairwise_resolvable_subsets_can_have_unresolvable_union(self):
        costs = subset_checks()
        for a, b in (("00", "01"), ("00", "10"), ("01", "10")):
            self.assertEqual(costs[frozenset((a, b))], 1)
        self.assertEqual(costs[frozenset(("00", "01", "10"))], 2)


if __name__ == "__main__":
    unittest.main()
