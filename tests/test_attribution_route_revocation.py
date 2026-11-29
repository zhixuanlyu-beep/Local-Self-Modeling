import unittest
from fractions import Fraction

from local_self_modeling.attribution_route_revocation_study import (
    FailureMonitor, failure_delays, fixed_delay_comparison, last_hit_probabilities, run_probabilities,
)


class AttributionRouteRevocationTests(unittest.TestCase):
    def test_revocation_age_resets_after_a_hit_and_withdrawal_is_final(self):
        alpha = Fraction(1, 240)
        monitor = FailureMonitor("dyadic", 3, alpha)
        for _ in range(4):
            self.assertFalse(monitor.observe(False))
        self.assertFalse(monitor.observe(True))
        delay = failure_delays("dyadic", 3, alpha, 5)[5]
        for _ in range(delay - 1):
            self.assertFalse(monitor.observe(False))
        self.assertTrue(monitor.observe(False))
        self.assertTrue(monitor.observe(True))
        self.assertEqual(monitor.revoked_at, 5 + delay)

    def test_independent_null_calculations_agree_across_multiple_alarm_times(self):
        delays = failure_delays("telescoping", 3, Fraction(1, 240), 64)
        risk = run_probabilities(delays, 3, 64)
        self.assertEqual(risk, last_hit_probabilities(delays, 3, 64))
        self.assertEqual(risk[delays[0]], Fraction(2, 3) ** delays[0])
        self.assertLess(risk[-1], Fraction(1, 240))

    def test_a_fixed_fast_detection_promise_spends_too_much_error(self):
        bound = fixed_delay_comparison(3, 20, 100)
        self.assertGreater(Fraction(*bound["minimum_lifetime_error_with_averaged_guarantee"]), Fraction(1, 240))


if __name__ == "__main__":
    unittest.main()
