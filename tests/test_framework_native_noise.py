import unittest

from local_self_modeling.framework_native_noise_study import collisions, matchings, reference_decode


class NativeNoiseTests(unittest.TestCase):
    def test_reference_reports_three_distinct_frame_outcomes(self):
        self.assertEqual(reference_decode((1, None, 0, 1)), (1, 0, 1))
        self.assertEqual(reference_decode((0, 1, 0, 1)), (0, 0, None))
        self.assertEqual(reference_decode((1, None, None, 1)), (0, 1, None))

    def test_disjoint_rule_context_enumeration_is_complete(self):
        counts = [1, 2, 10, 76, 764]
        for ports, expected in zip(range(0, 9, 2), counts):
            contexts = set(matchings(tuple(range(ports))))
            self.assertEqual(len(contexts), expected)
            for context in contexts:
                covered = sorted(port for pair in context for port in pair if port is not None)
                self.assertEqual(covered, list(range(ports)))

    def test_three_sample_collision_has_both_hidden_values(self):
        self.assertEqual(len(collisions()), 6)
        self.assertIn((0, None, 1), collisions())


if __name__ == "__main__":
    unittest.main()
