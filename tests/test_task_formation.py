from copy import deepcopy
import unittest

from local_self_modeling.diagnosis import Experiment, shortest_fixed_probes
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_formation import Task, form, synthesize, verify_certificate
from local_self_modeling.task_formation_study import examples, replay


class TaskFormationTests(unittest.TestCase):
    def setUp(self):
        self.examples = dict(examples())

    def test_no_probe_is_needed_if_both_hidden_implementations_allow_the_command(self):
        task = self.examples["hidden_twins"]
        certificate = synthesize(task)
        verify_certificate(task, certificate)
        model, trace = form(task, certificate, lambda _: self.fail("a probe is unnecessary"))
        self.assertEqual(model, {"0": "0", "1": "1"})
        self.assertEqual(trace, [])

    def test_late_goal_obligation_is_stricter_than_two_separate_early_strategies(self):
        task = self.examples["early_only"]
        late = synthesize(task)
        verify_certificate(task, late)
        self.assertIsNone(late["initial_rank"])
        for goal in task.goals:
            early = synthesize(task, (goal,))
            verify_certificate(task, early, (goal,))
            self.assertEqual(early["initial_rank"], 1)
            self.assertEqual(len(replay(task, early)), 2)

    def test_verifier_rejects_a_false_rank_or_an_impossible_defeating_signal(self):
        task = self.examples["adaptive_only"]
        cert = deepcopy(synthesize(task))
        row = next(row for row in cert["states"] if set(row["belief"]) == task.plant.initial)
        cert["initial_rank"] = row["rank"] = 1
        with self.assertRaises(EvidenceError):
            verify_certificate(task, cert)
        task = self.examples["pairwise_trap"]
        cert = synthesize(task)
        cert["states"][0]["obstruction"]["defeating_observations"]["sense"] = 4
        with self.assertRaises(EvidenceError):
            verify_certificate(task, cert)

    def test_adaptive_probing_can_be_necessary(self):
        task = self.examples["adaptive_only"]
        cert = synthesize(task)
        self.assertEqual(cert["initial_rank"], 2)
        fixed = shortest_fixed_probes(task.plant, terminal=lambda belief: task.ready(belief, task.goals))
        self.assertIsNone(fixed)

    def test_empty_probe_menu_has_only_the_immediate_readout_option(self):
        plant = Experiment((), frozenset({"a", "b"}), {"a": "a", "b": "b"}, {"a": (), "b": ()})
        task = Task(plant, ("reach",), ("go",), {"a": ("reach",), "b": (None,)})
        cert = synthesize(task)
        verify_certificate(task, cert)
        self.assertIsNone(cert["initial_rank"])
        self.assertEqual(cert["states"][0]["obstruction"]["defeating_observations"], {})


if __name__ == "__main__":
    unittest.main()
