import unittest

from local_self_modeling.framework_native_formation import disposition
from local_self_modeling.framework_native_formation_study import infer


class NativeFormationTests(unittest.TestCase):
    def test_rows_follow_observation_tags_in_either_order(self):
        records = ((1, 0, 1), (0, 1, 0))
        expected = "ready", ((1, 1, 0), (0, 0, 1))
        self.assertEqual(infer(records), expected)
        self.assertEqual(infer(records[::-1]), expected)

    def test_a_tag_collision_or_unreachable_goal_cannot_publish(self):
        self.assertEqual(infer(((0, 0, 1), (0, 1, 0))), ("conflicting_tag", None))
        self.assertEqual(infer(((0, 0, 1), (0, 0, 1))), ("missing_tag", None))
        self.assertEqual(infer(((0, 0, 0), (1, 1, 0))), ("target_unreachable", None))

    def test_altered_receipts_change_only_their_own_row(self):
        _, original = infer(((0, 0, 1), (1, 1, 0)))
        _, altered = infer(((0, 1, 0), (1, 1, 0)))
        self.assertEqual(altered, ((1, 1, 0), original[1]))
        self.assertNotEqual(altered[0], original[0])

    def test_native_diagnostic_distinguishes_the_observed_obstruction(self):
        self.assertEqual(disposition((0, 0), (1, 0)), "ready")
        self.assertEqual(disposition((0, 0), None), "target_unreachable")
        self.assertEqual(disposition((0, 0), (0, 0)), "missing_tag")
        self.assertEqual(disposition((0, 0), (0, 1)), "conflicting_tag")


if __name__ == "__main__":
    unittest.main()
