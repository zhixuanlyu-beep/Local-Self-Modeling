import unittest

from local_self_modeling.attribution_clock_study import fixtures, independent_relations, timing_relations


class AttributionClockTests(unittest.TestCase):
    def test_parity_restores_a_predictable_inversion(self):
        contrast = fixtures()["invert_total"]
        self.assertEqual([row["bound"] for row in contrast["including_zero"]], [(0, 1, 2)])
        self.assertEqual([row["bound"] for row in contrast["parity"]], [(0, 1, 2), (1, 2, 1)])

    def test_positive_closure_excludes_the_pre_reset_state(self):
        relation = (1, 1, 1, 1)
        result = timing_relations(relation)
        self.assertEqual(result, independent_relations(relation))
        self.assertEqual(result["positive_unknown"], (relation,))
        self.assertEqual(result["including_zero"], ((1, 3, 5, 9),))
        self.assertEqual(result["parity"], ((1, 3, 5, 9), relation))


if __name__ == "__main__":
    unittest.main()
