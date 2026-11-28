import unittest

from local_self_modeling.diagnosis import Experiment
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_sequence import SequenceTask, act, prepare, synthesize_sequence, verify_sequence
from local_self_modeling.task_sequence_study import examples_sequence, replay


class TaskSequenceTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = dict(examples_sequence())

    def test_action_feedback_can_replace_preparation(self):
        task = self.fixtures["feedback_only"]
        visible = synthesize_sequence(task)
        blind = synthesize_sequence(task, blind=True)
        verify_sequence(task, visible)
        verify_sequence(task, blind, blind=True)
        self.assertEqual(visible["frontier"], [[0, 2]])
        self.assertEqual(blind["frontier"], [])
        frozen, trace = prepare(task, visible, 2, lambda _: self.fail("no preparation probe should run"))
        observations = iter((1, 0))
        after, commands = act(task, visible, frozen, "0", lambda _: next(observations))
        self.assertEqual(trace, [])
        self.assertEqual(after, frozenset({"0"}))
        self.assertEqual(len(commands), 2)

    def test_frontier_has_both_minimal_budget_pairs(self):
        task = self.fixtures["strict_tradeoff"]
        proof = synthesize_sequence(task)
        self.assertEqual(proof["frontier"], [[1, 1], [0, 3]])
        self.assertEqual([case["bound"] for case in replay(task, proof)], proof["frontier"])
        proof["frontier"].pop()
        with self.assertRaises(EvidenceError):
            verify_sequence(task, proof)

    def test_feedback_cannot_undo_a_wrong_irreversible_command(self):
        task = self.fixtures["prepare_essential"]
        proof = synthesize_sequence(task)
        verify_sequence(task, proof)
        self.assertEqual(proof["frontier"], [[1, 1]])
        row = next(row for row in proof["control"]["0"] if set(row["belief"]) == task.probes.initial)
        self.assertIsNone(row["rank"])
        row["trap"]["left"] = 99
        with self.assertRaises(EvidenceError):
            verify_sequence(task, proof)

    def test_satisfied_goal_can_stop_without_an_action(self):
        end = frozenset({"done"})
        experiment = Experiment((), end, {"done": "done"}, {"done": ()})
        task = SequenceTask(experiment, (), {"done": ()}, {"go": end})
        proof = synthesize_sequence(task)
        verify_sequence(task, proof)
        self.assertEqual(proof["frontier"], [[0, 0]])
        self.assertEqual(act(task, proof, end, "go", lambda _: self.fail("goal already achieved")), (end, []))


if __name__ == "__main__":
    unittest.main()
