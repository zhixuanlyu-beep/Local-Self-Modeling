import unittest

from local_self_modeling.framework import Memory, SLOTS, assemble
from local_self_modeling.framework_drift import ACT, Revision, VersionedBody, control
from local_self_modeling.framework_drift_study import exact, histories, stressed_histories
from local_self_modeling.framework_noise import Faults
from local_self_modeling.framework_noise_study import placements


class FrameworkDriftTests(unittest.TestCase):
    def setUp(self):
        self.wiring = assemble(1563, SLOTS)
        self.context = (0, 0, 0, 0)
        self.router = [1, 0, 0, 1]

    def test_late_change_rejects_stale_action_and_reacquires(self):
        events = (Revision(0, ACT, (1, 0)),)
        result = control("standard", self.context, self.wiring, self.router, events, Faults())
        self.assertEqual(result, exact("standard", self.context, 1563, self.router, events))
        self.assertEqual(result["outcome"], 0)
        self.assertEqual([row[-1] for row in result["history"]], [0, 1])
        self.assertEqual([row[2] for row in result["history"]], [ACT, None])

    def test_return_to_original_body_still_revokes_old_model(self):
        body = VersionedBody("standard", self.context)
        memory = Memory(self.wiring)
        self.assertEqual(body.capture(), 0)
        with self.assertRaisesRegex(ValueError, "completed acquisition"):
            body.seal(0, self.wiring, memory)
        for position in range(8):
            body.tagged_sample(self.wiring.sensor, position)
        first, target = body.seal(0, self.wiring, memory)
        body.revise((1, 0))
        body.revise((0, 0))
        self.assertIsNone(body.fire(first, self.router[2 * first.bit + target]))
        self.assertFalse(body.fired)
        self.assertEqual(body.capture(), 2)
        for position in range(8):
            body.tagged_sample(self.wiring.sensor, position)
        latest, target = body.seal(2, self.wiring, memory)
        self.assertEqual(body.fire(latest, self.router[2 * latest.bit + target]), target)
        with self.assertRaisesRegex(ValueError, "already fired"):
            body.fire(latest, 0)

    def test_faults_after_restarts_and_causal_intervention(self):
        for events in stressed_histories(self.context):
            for flip, erase in placements(8):
                fault = Faults(flip, erase)
                for override in (False, True):
                    result = control("standard", self.context, self.wiring, self.router, events,
                                     fault, override=override)
                    self.assertEqual(result, exact("standard", self.context, 1563, self.router,
                                                  events, override=override))
                    self.assertEqual(result["outcome"], int(override))

    def test_third_change_exhausts_without_an_unauthorized_action(self):
        events = tuple(Revision(attempt, ACT, (int(attempt % 2 == 0), 0)) for attempt in range(3))
        result = control("standard", self.context, self.wiring, self.router, events, Faults())
        self.assertEqual(result, exact("standard", self.context, 1563, self.router, events))
        self.assertEqual(result["status"], "exhausted")
        self.assertIsNone(result["outcome"])
        self.assertTrue(all(row[2] == ACT for row in result["history"]))

    def test_revision_placement_classes_are_unique(self):
        cases = list(histories(self.context[:2]))
        self.assertEqual(len(cases), 1021)
        self.assertEqual(len(set(cases)), len(cases))
