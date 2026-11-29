import unittest

from local_self_modeling.attribution_uncertain_coverage_study import (
    BLIND_CONTROL, FEEDBACK_ONLY, POSSIBLE_ONLY, avoidance_rows, classify_routing, literal_coverage, literal_rows,
    physical_control, target_certificate,
)


class AttributionUncertainCoverageTests(unittest.TestCase):
    def test_possible_visible_and_blind_coverage_are_distinct(self):
        self.assertEqual(classify_routing(POSSIBLE_ONLY)[:3], (True, False, False))
        self.assertEqual(classify_routing(FEEDBACK_ONLY)[:3], (True, True, False))
        self.assertEqual(classify_routing(BLIND_CONTROL)[:3], (True, True, True))
        self.assertEqual(target_certificate(avoidance_rows(FEEDBACK_ONLY, 2)), (None, (1, 1)))

    def test_every_allowed_path_supplies_the_necessary_self_probes(self):
        word = (0, 0, 1, 0, 1, 1)
        self.assertTrue(literal_coverage(literal_rows(BLIND_CONTROL), word))
        control = physical_control(word)
        self.assertGreater(control["paths"], 3)
        self.assertEqual(control["learned_update"], (0, 1, 1, 0))


if __name__ == "__main__":
    unittest.main()
