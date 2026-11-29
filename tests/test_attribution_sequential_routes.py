import unittest
from fractions import Fraction

from local_self_modeling.attribution_sequential_routes_study import (
    continuation_control, crossing_probabilities, mixture_boundary, mixture_value, polynomial_integral,
)


class AttributionSequentialRoutesTests(unittest.TestCase):
    def test_mixture_handles_empty_and_all_hit_histories(self):
        self.assertEqual(mixture_value(0, 0, 3), Fraction(1))
        self.assertEqual(mixture_value(1, 1, 3), Fraction(2))
        self.assertEqual(mixture_value(7, 7, 6), polynomial_integral(7, 7, 6))
        boundary = [mixture_boundary(n, 6, Fraction(480)) for n in range(1, 7)]
        self.assertEqual(crossing_probabilities(boundary, (1, 1)), [0, 0, 0, 0, 0, 1, 1])

    def test_published_certificate_does_not_detect_future_change(self):
        control = continuation_control(((1, 0), (2, 1), (0, 2)), (6, 3), Fraction(480))
        self.assertEqual([entry["moves"] for entry in control["published"]], [15, 24])
        self.assertTrue(control["future"]["stationary"]["coverage_complete"])
        self.assertFalse(control["future"]["after_publication_change"]["coverage_complete"])


if __name__ == "__main__":
    unittest.main()
