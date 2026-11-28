from copy import deepcopy
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_memory import minimum_memory, synthesize_bounded
from local_self_modeling.task_memory_reference import total_machine_exists, verify_controller
from local_self_modeling.task_memory_study import memory_examples


class TaskMemoryTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = dict(memory_examples())

    def test_reachable_memory_loop_can_finish_as_the_body_changes(self):
        task = self.fixtures["repeated_probe"]
        answer = minimum_memory(task)
        controller = answer["controller"]
        self.assertEqual(answer["memory"], 2)
        self.assertIn([0, 0], controller[0]["updates"])
        self.assertEqual(verify_controller(task, controller)["worst_probes"], 4)
        broken = deepcopy(controller)
        broken[0]["updates"] = [[0, 0], [1, 0]]
        with self.assertRaisesRegex(EvidenceError, "cycles"):
            verify_controller(task, broken)

    def test_speed_bound_changes_memory_minimum(self):
        task = self.fixtures["tradeoff"]
        self.assertEqual(minimum_memory(task, horizon=2)["memory"], 3)
        self.assertIsNone(synthesize_bounded(task, 2, horizon=3)[0])
        self.assertFalse(total_machine_exists(task, 2, horizon=3)[0])
        self.assertTrue(total_machine_exists(task, 2, horizon=4)[0])

    def test_shared_readout_can_choose_a_different_common_command(self):
        task = self.fixtures["shared_readout"]
        answer = minimum_memory(task, horizon=1)
        self.assertEqual(answer["memory"], 2)
        self.assertEqual(answer["controller"][1]["model"], {"go": "middle"})
        verify_controller(task, answer["controller"], horizon=1)

    def test_impossible_plant_has_no_finite_memory_bound(self):
        self.assertIsNone(minimum_memory(self.fixtures["pairwise_trap"])["memory"])


if __name__ == "__main__":
    unittest.main()
