import unittest

from local_self_modeling.attribution_calibration_study import (
    SAFE, UNKNOWN, UNSAFE, classify, covered_lower_bound, learned_table, observation,
)


class AttributionCalibrationTests(unittest.TestCase):
    def test_clean_partial_calibration_stays_unknown(self):
        records = ((0, ("",)), (1, ("b",)), (0, ("", "a")), None)
        self.assertEqual(classify(records), UNKNOWN)
        complete = (*records[:3], observation(1, 0, ("b", "b", "b")))
        self.assertEqual(classify(complete), SAFE)
        self.assertEqual(learned_table(complete), (0, 1, 1, 0))

    def test_even_receipts_can_rule_out_all_safe_completions(self):
        self.assertEqual(classify(((0, ("a", "b")), None, None, None)), UNSAFE)
        self.assertEqual(classify(((1, ("",)), None, None, None)), UNSAFE)

    def test_a_hidden_third_result_prevents_a_shorter_guarantee(self):
        evidence = covered_lower_bound()
        self.assertEqual(evidence["worst_case_requests"], 12)
        self.assertEqual(evidence["partial_pull_vectors"], 255)
        for row in evidence["alternatives"]:
            self.assertEqual(row["cycle"][0], row["cycle"][1])
            self.assertNotEqual(row["cycle"][1], row["cycle"][2])


if __name__ == "__main__":
    unittest.main()
