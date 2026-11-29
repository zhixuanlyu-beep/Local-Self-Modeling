import unittest
from fractions import Fraction

from local_self_modeling.attribution_certified_routing_study import STAR, persistence_control, star_witness


class AttributionCertifiedRoutingTests(unittest.TestCase):
    def test_one_persistent_route_can_close_the_certified_scope(self):
        control = persistence_control()
        self.assertEqual(control["certificate"], STAR)
        self.assertEqual(control["closed_subset"], [0, 1])

    def test_three_rare_advances_are_required_on_the_incomplete_star(self):
        for denominator in (3, 6):
            self.assertEqual(star_witness(denominator, 2, Fraction(1))["coverage_gated_false_acceptance"], 0)
            failure = 1 - Fraction(1, denominator ** 3)
            self.assertGreater(star_witness(denominator, 3, failure)["replay"]["cases"], 0)


if __name__ == "__main__":
    unittest.main()
