import unittest

from local_self_modeling.attribution_memory_study import WORLDS
from local_self_modeling.attribution_transfer_study import alternatives, analyze


class AttributionTransferTests(unittest.TestCase):
    def test_environment_rewrite_changes_which_old_information_is_needed(self):
        row = analyze("paired_action", alternatives(0), full=True)[1]
        self.assertEqual(row["bound"], [2, 2, 1])
        self.assertTrue(row["old_body_required"])
        self.assertFalse(row["old_environment_required"])
        self.assertEqual(row["witness"]["groups"], (("00", "01"), ("10", "11")))

    def test_unchanged_environment_is_a_distinct_kind_of_transfer(self):
        row = analyze("paired_action", alternatives(1))[1]
        self.assertEqual(row["bound"], [1, 2, 1])
        self.assertFalse(row["old_body_required"])
        self.assertTrue(row["old_environment_required"])

    def test_joint_unrestricted_rewrite_erases_the_value_of_old_probes(self):
        rows = analyze("paired_action", dict.fromkeys(WORLDS, WORLDS))
        self.assertEqual([row["bound"] for row in rows], [[0, 1, 2]])


if __name__ == "__main__":
    unittest.main()
