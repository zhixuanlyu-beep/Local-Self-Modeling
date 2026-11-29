import unittest
from fractions import Fraction

from local_self_modeling.renewal_information_rate_study import (
    REWARD, STEP_MASS, SWITCH, best_feedback, gain_and_bias, physical_rows,
    propagate, threshold_exponent, verify_physical_likelihood,
)


class RenewalInformationRateTests(unittest.TestCase):
    def test_optimal_feedback_moves_to_the_more_informative_state(self):
        policy = best_feedback(SWITCH, REWARD)
        self.assertEqual(policy, (1, 0))
        self.assertEqual(gain_and_bias(SWITCH, REWARD, policy),
                         (Fraction(6, 7), (0, Fraction(8, 7))))

    def test_exact_likelihood_includes_both_laws_and_rounds_up(self):
        start = {(1, 0): 1}
        null, alternative = (propagate(start, physical_rows((1, 0), law)) for law in (0, 1))
        self.assertEqual((null[(1, 2)], alternative[(1, 2)]), (14, 126))
        verify_physical_likelihood(null, alternative, STEP_MASS)
        self.assertEqual(threshold_exponent(Fraction(1, 9)), 2)
        self.assertEqual(threshold_exponent(Fraction(1, 10)), 3)
