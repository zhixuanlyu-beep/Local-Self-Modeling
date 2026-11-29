import unittest

from local_self_modeling.reference_frame_study import observation_and_query, physical_start, preservation


class ReferenceFrameTests(unittest.TestCase):
    def test_equal_size_observation_alphabets_can_distinguish_different_facts(self):
        cases = observation_and_query()
        self.assertEqual(cases["body"]["body"]["first_commands"], 1)
        self.assertIsNone(cases["body"]["total"]["first_commands"])
        self.assertIsNone(cases["xor"]["body"]["first_commands"])
        self.assertEqual(cases["xor"]["total"]["first_commands"], 1)
        self.assertEqual(cases["xor"]["body"]["measure_replay"][0]["candidates"], ["b0e0", "b1e1"])

    def test_changing_the_physical_start_changes_the_deadline(self):
        cases = physical_start()
        self.assertEqual(cases["open"]["minimum_blackout"], 1)
        self.assertIsNone(cases["locked"]["minimum_blackout"])

    def test_relabeling_preserves_a_shared_receipt_and_its_unsafe_outcome(self):
        cases = preservation()
        self.assertEqual(cases["guarded"]["measure_replay"][0]["candidates"], ["a", "lost"])
        self.assertIsNone(cases["guarded"]["first_commands"])
        self.assertEqual(cases["free"]["first_commands"], 1)


if __name__ == "__main__":
    unittest.main()
