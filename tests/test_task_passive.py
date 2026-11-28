import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_discovery_study import BINARY
from local_self_modeling.task_live import compile_family
from local_self_modeling.task_passive import CommandSchedule, observe_passively
from local_self_modeling.task_passive_study import checked, periodic_schedule


class TaskPassiveTests(unittest.TestCase):
    zero = (((0, 0), (0, 0)),)
    b_differs = (((0, 0), (1, 0)),)
    aa_differs = (((0, 1), (0, 0)), ((1, 1), (0, 0)))

    def test_both_commands_can_recur_while_ambiguity_stays_forever(self):
        family = compile_family(BINARY, (self.zero, self.aa_differs))
        schedule = CommandSchedule(BINARY, ((0, 0),))
        result = checked(family, schedule, BINARY)
        self.assertEqual(result["status"], "fair_ambiguity")
        witness = result["witness"]
        word = witness["prefix"] + witness["loop"] * 12
        model, trace = observe_passively(family, schedule, ((BINARY[i], 0) for i in word))
        self.assertIsNone(model)
        self.assertTrue(all(row[2] == 2 for row in trace))

    def test_fair_but_no_time_bound_until_the_schedule_forces_evidence(self):
        family = compile_family(BINARY, (self.zero, self.b_differs))
        unrestricted = CommandSchedule(BINARY, ((0, 0),))
        result = checked(family, unrestricted, BINARY)
        self.assertEqual(result["status"], "eventual_unbounded")
        self.assertEqual(checked(family, unrestricted, ())["status"], "fair_ambiguity")
        alternating = periodic_schedule(BINARY)
        result = checked(family, alternating, BINARY)
        self.assertEqual((result["status"], result["deadline"]), ("bounded", 2))
        model, _ = observe_passively(family, alternating, (("a", 0), ("b", 1)))
        self.assertEqual(model.predict(("b", "a", "b")), (1, 0, 1))
        with self.assertRaisesRegex(EvidenceError, "violates the declared schedule"):
            observe_passively(family, alternating, (("b", 1),))

    def test_impossible_fairness_and_dead_end_prefixes(self):
        family = compile_family(BINARY, (self.zero, self.b_differs))
        impossible = CommandSchedule(BINARY, ((0, None),))
        self.assertEqual(checked(family, impossible, BINARY)["status"], "no_fair_run")
        schedule = CommandSchedule(BINARY, ((1, 2), (1, None), (2, 2)))
        result = checked(family, schedule, BINARY)
        self.assertEqual((result["status"], result["deadline"]), ("bounded", 1))


if __name__ == "__main__":
    unittest.main()
