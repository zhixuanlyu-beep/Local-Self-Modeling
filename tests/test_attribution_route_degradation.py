import unittest
from fractions import Fraction

from local_self_modeling.attribution_route_degradation_study import (
    LikelihoodMonitor, binomial_cdf, failure_run_limit, information_lower_bound,
)


class AttributionRouteDegradationTests(unittest.TestCase):
    def test_a_hit_preserves_evidence_from_already_started_windows(self):
        monitor = LikelihoodMonitor(Fraction(1, 3), Fraction(1, 4), Fraction(1, 240))
        self.assertFalse(monitor.observe(False))
        self.assertEqual(monitor.evidence, Fraction(17, 16))
        self.assertFalse(monitor.observe(True))
        self.assertEqual(monitor.evidence, Fraction(173, 192))

    def test_weaker_changes_need_more_information(self):
        floor, alpha, target = Fraction(1, 3), Fraction(1, 240), Fraction(9, 10)
        mild = information_lower_bound(floor, Fraction(1, 4), target, alpha)
        stronger = information_lower_bound(floor, Fraction(1, 6), target, alpha)
        self.assertGreater(mild, stronger)
        self.assertEqual(failure_run_limit(floor, alpha)["misses_forever_lower_bound"], (89, 100))
        self.assertEqual(binomial_cdf(2, 1, Fraction(1, 4)), Fraction(15, 16))


if __name__ == "__main__":
    unittest.main()
