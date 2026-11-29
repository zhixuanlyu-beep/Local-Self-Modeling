import unittest

from local_self_modeling.attribution_blind_coverage_study import CLEAN, fixtures, learn, lower_bounds, output_row
from local_self_modeling.attribution_calibration_study import SAFE, UNSAFE


class AttributionBlindCoverageTests(unittest.TestCase):
    def test_a_hidden_mode_can_share_the_earlier_modes_observed_row(self):
        routing = ((1, 0), (2, 0), (2, 2))
        outputs = (CLEAN, CLEAN, output_row(""))
        self.assertEqual(learn(2, routing, outputs, "00")[0], SAFE)
        self.assertEqual(learn(3, routing, outputs, "00")[0], UNSAFE)

    def test_blind_calibration_learns_the_swapped_receipt_meaning(self):
        case = fixtures()["learned_inverted_polarity"]
        self.assertEqual(case["decision"], SAFE)
        for run in case["runs"]:
            self.assertEqual(run["table"], (0, 1, 1, 0))
            self.assertEqual(len(run["deployment"]), 24)

    def test_prefix_witnesses_cover_both_depth_and_sampling_cost(self):
        limits = lower_bounds((1, 3))
        self.assertEqual(limits["cases"], 32)
        _, three = limits["sizes"]
        self.assertEqual((three["depth"], three["capped_episodes"], three["capped_receipt_rows"]), (2, 4, 7))
        self.assertEqual(three["uncapped_episodes_lower_bound"], 2)


if __name__ == "__main__":
    unittest.main()
