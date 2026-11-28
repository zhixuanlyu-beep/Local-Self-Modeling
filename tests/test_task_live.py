import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_discovery import ReceiptModel
from local_self_modeling.task_discovery_study import BINARY
from local_self_modeling.task_live import LiveLearner, bounded_family, preset_word
from local_self_modeling.task_live_study import controls, physical_run


class TaskLiveTests(unittest.TestCase):
    def test_observation_and_merging_are_independent_paths_to_consensus(self):
        outcomes = controls()
        observed = outcomes["receipts_without_merging"]
        self.assertNotEqual(observed[0]["model"], observed[1]["model"])
        merged = outcomes["merging_without_new_information"]
        self.assertEqual(merged[0]["trace"], merged[1]["trace"])
        self.assertEqual(merged[0]["model"], merged[1]["model"])

    def test_fixed_word_and_adaptive_run_both_predict_at_their_own_endpoints(self):
        family = bounded_family(BINARY, (0, 1), 2)
        learner = LiveLearner(family)
        physical = ReceiptModel(BINARY, (((0, 1), (1, 0)), ((1, 0), (0, 0))))
        word, potential = preset_word(family)
        self.assertEqual(potential[-1], 0)
        self.assertTrue(all(before > after for before, after in zip(potential, potential[1:])))
        adaptive = physical_run(physical, learner.adapt, 2)
        fixed = physical_run(physical, lambda interact: learner.follow_preset(word, interact), 2)
        self.assertEqual(len(fixed["trace"]), len(word))
        self.assertEqual(adaptive["trace"][-1][-1], 1)

    def test_unknown_receipt_and_premature_stop_do_not_publish_a_model(self):
        learner = LiveLearner(bounded_family(BINARY, (0, 1), 1))
        with self.assertRaisesRegex(EvidenceError, "contradicts every candidate"):
            learner.adapt(lambda command: 2)
        with self.assertRaisesRegex(EvidenceError, "distinct possible behaviors"):
            learner.follow_preset((), lambda command: 0)


if __name__ == "__main__":
    unittest.main()
