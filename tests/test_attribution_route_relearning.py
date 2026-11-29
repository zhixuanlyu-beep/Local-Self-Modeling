import unittest
from fractions import Fraction

from local_self_modeling.attribution_route_relearning_study import (
    RouteLifecycle, fixed_window, repeated_failed_repairs, stage_allowance,
)


class AttributionRouteRelearningTests(unittest.TestCase):
    def test_an_acknowledged_repair_clears_previous_route_evidence(self):
        route = RouteLifecycle(Fraction(1, 3), Fraction(1, 6), Fraction(1, 240))
        route.open_repair()
        for _ in range(8):
            route.observe(True)
        self.assertTrue(route.usable)
        route.open_repair()
        self.assertEqual((route.epoch, route.trials, route.hits), (2, 0, 0))
        for _ in range(24):
            self.assertEqual(route.observe(False), "learning")
        self.assertFalse(route.usable)

    def test_epoch_threshold_and_independent_error_allocation(self):
        alpha = Fraction(1, 240)
        self.assertEqual(stage_allowance(alpha, 1), Fraction(1, 960))
        self.assertEqual(fixed_window(12, Fraction(1, 3), alpha)["last_viable_epoch"], 10)
        result = repeated_failed_repairs(256, 24, Fraction(1, 3), alpha)
        self.assertGreater(Fraction(*result["reused_ever_error"]), alpha)
        self.assertLess(Fraction(*result["allocated_ever_error"]), alpha / 2)


if __name__ == "__main__":
    unittest.main()
