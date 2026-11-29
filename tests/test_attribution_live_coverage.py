import unittest

from local_self_modeling.attribution_live_coverage_study import exact_words, irreversible_choice, physical_controls


class AttributionLiveCoverageTests(unittest.TestCase):
    def test_shortest_words_are_checked_against_every_shorter_word(self):
        _, words, results = exact_words((1, 2, 3))
        self.assertEqual(words, {1: (), 2: (0, 1), 3: (0, 0, 1, 0, 1, 1)})
        self.assertEqual([row["excluded_words"]["cases"] for row in results], [0, 3, 63])

    def test_continuous_survey_learns_safe_updates_and_rejects_hidden_faults(self):
        observed = physical_controls((0, 0, 1, 0, 1, 1))
        self.assertEqual({name: case["verdict"] for name, case in observed.items()},
                         {"learned_swapped_meaning": "safe", "late_silent_odd": "unsafe", "late_shared_receipt": "unsafe"})
        self.assertEqual([run["table"] for run in observed["learned_swapped_meaning"]["runs"]], [(0, 1, 1, 0)] * 4)

    def test_either_first_choice_can_hide_an_initially_available_branch(self):
        blocked = irreversible_choice()["cases"]
        self.assertEqual([case["blocked_first_move"] for case in blocked], [0, 1])
        self.assertEqual([len(case["replays"]) for case in blocked], [32, 32])


if __name__ == "__main__":
    unittest.main()
