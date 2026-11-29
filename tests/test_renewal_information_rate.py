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

    def test_open_loop_expected_information_follows_the_proved_bound(self):
        best_at_eight = (Fraction(186229, 32768), Fraction(452191, 65536))
        for entry, expected in enumerate(best_at_eight):
            frontier = [(Fraction(entry), Fraction(0))]
            for steps in range(1, 9):
                next_frontier = []
                for rich_probability, accumulated in frontier:
                    for action in (0, 1):
                        poor_probability = 1 - rich_probability
                        next_rich = (poor_probability * SWITCH[0][action]
                                     + rich_probability * (1 - SWITCH[1][action]))
                        reward = (poor_probability * REWARD[0][action]
                                  + rich_probability * REWARD[1][action])
                        next_frontier.append((next_rich, accumulated + reward))
                frontier = next_frontier
                best = max(accumulated for _, accumulated in frontier)
                self.assertLessEqual(best, Fraction(3, 4) * steps + Fraction(7, 4))
            self.assertEqual(best, expected)
