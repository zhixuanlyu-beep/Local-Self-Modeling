import unittest

from local_self_modeling.attribution_feedback_risk_study import binary_control, feedback_layer, replay_feedback
from local_self_modeling.attribution_robust_risk_study import CHAIN, direct_layers


class AttributionFeedbackRiskTests(unittest.TestCase):
    def test_feedback_removes_the_fair_command_penalty_from_each_rare_advance(self):
        for denominator in (3, 6):
            _, _, layers = direct_layers(CHAIN, 0, denominator, 2, step=feedback_layer)
            self.assertEqual(layers[-1][0], denominator ** 2 - 1)
            row = {"routing": CHAIN, "moves": 2, "probability": (denominator ** 2 - 1, denominator ** 2)}
            self.assertEqual(replay_feedback(row, denominator)["probability"], row["probability"])

    def test_binary_feedback_handles_every_hidden_entry_in_two_moves(self):
        result = binary_control()
        self.assertEqual(result["blind_risk"], (2, 3))
        self.assertEqual(result["binary_risk"], (0, 1))
        self.assertEqual([row["commands"] for row in result["binary_replays"]], [(0, 1), (1, 0), (0, 0)])


if __name__ == "__main__":
    unittest.main()
