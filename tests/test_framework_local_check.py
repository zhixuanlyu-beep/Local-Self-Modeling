import unittest

from local_self_modeling.framework import SLOTS, assemble
from local_self_modeling.framework_drift import ACT, Revision
from local_self_modeling.framework_local_check import LocalBody, control
from local_self_modeling.framework_local_check_study import exact, guard_matrix, schedules, stressed
from local_self_modeling.framework_noise import Faults
from local_self_modeling.framework_noise_study import placements


class LocalCheckTests(unittest.TestCase):
    def setUp(self):
        self.context = (0, 0, 0, 0)
        self.wiring = assemble(1563, SLOTS)
        self.router = [1, 0, 0, 1]

    def run_control(self, events=(), fault=Faults(), guard=Faults(), *, override=False):
        result = control("standard", self.context, self.wiring, self.router, events, fault, guard,
                         override=override)
        self.assertEqual(result, exact("standard", self.context, 1563, self.router, events, fault,
                                       override=override))
        return result

    def test_unrelated_change_does_not_invalidate_prediction(self):
        result = self.run_control((Revision(0, ACT, (0, 1)),))
        self.assertEqual(result["revisions"], 1)
        self.assertEqual(len(result["history"]), 1)
        self.assertEqual(result["outcome"], 0)
        self.assertFalse(hasattr(LocalBody("standard", (0, 0), 0), "generation"))

    def test_relevant_late_change_requires_fresh_predictions(self):
        result = self.run_control((Revision(0, ACT, (1, 0)),))
        self.assertEqual([entry["failure"] for entry in result["history"]], ["effect_changed", None])
        self.assertEqual([entry["command"] for entry in result["history"]], [0, 1])

    def test_mixed_frame_rejected_before_goal(self):
        result = self.run_control((Revision(0, 2, (1, 0)),))
        self.assertEqual(result["history"][0], {"samples": 4, "failure": "ambiguous_measurement"})
        self.assertEqual(result["outcome"], 0)

    def test_observation_faults_and_wrong_internal_prediction(self):
        for flip, erase in placements(8):
            fault = Faults(flip, erase)
            guard = Faults(0, 1)
            for events in stressed(self.context):
                self.assertEqual(self.run_control(events, fault, guard)["outcome"], 0)
            wrong = self.run_control((), fault, guard, override=True)
            self.assertEqual(wrong["status"], "exhausted")
            self.assertTrue(all(row["failure"] == "effect_changed" for row in wrong["history"]))

    def test_guard_bound_and_exhaustive_schedule_count(self):
        self.assertEqual(guard_matrix(execute=True), guard_matrix(execute=False))
        self.assertEqual(guard_matrix(execute=True)["cases"], 168)
        cases = list(schedules((0, 0)))
        self.assertEqual(len(set(cases)), 1426)
        self.assertEqual(len(cases), len(set(cases)))
