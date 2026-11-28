import unittest

from local_self_modeling.framework_native_recovery import Resources
from local_self_modeling.framework_native_recovery_study import reference


class NativeRecoveryTests(unittest.TestCase):
    def test_compound_fault_reuses_successful_alternate_change(self):
        rounds = reference(Resources(False, True, False, True), 0, 0)
        self.assertEqual(list(rounds), ["primary", "alternate", "feedback"])
        self.assertEqual([case.status for case in rounds.values()], ["missing_tag", "conflicting_tag", "ready"])
        self.assertEqual([case.effect for case in rounds.values()], [0, 1, 0])

    def test_missing_resources_preserve_distinct_terminal_diagnoses(self):
        no_change = reference(Resources(False, False, True, True), 1, 0)
        no_feedback = reference(Resources(True, True, False, False), 1, 0)
        self.assertEqual(list(no_change), ["primary", "alternate"])
        self.assertEqual(no_change["alternate"].status, "missing_tag")
        self.assertEqual(list(no_feedback), ["primary", "feedback"])
        self.assertEqual(no_feedback["feedback"].status, "conflicting_tag")

    def test_unreachable_goal_does_not_launch_either_repair(self):
        rounds = reference(Resources(True, True, False, True, False), 1, 1)
        self.assertEqual(list(rounds), ["primary"])
        self.assertEqual(rounds["primary"].status, "target_unreachable")


if __name__ == "__main__":
    unittest.main()
