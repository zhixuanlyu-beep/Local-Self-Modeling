import unittest
from unittest.mock import patch

from local_self_modeling.framework import SLOTS, assemble
from local_self_modeling.framework_drift import Revision
from local_self_modeling.framework_local_check_study import schedules
from local_self_modeling.framework_noise import Faults
from local_self_modeling.framework_noise_study import placements
from local_self_modeling.framework_permit import COMMIT, CONFIRM, FIRST_PROBE, PermitBody, control
from local_self_modeling.framework_permit_study import probe_matrix, reference, stressed


class PermitTests(unittest.TestCase):
    def setUp(self):
        self.context = (0, 0, 0, 0)
        self.wiring = assemble(1563, SLOTS)
        self.router = [1, 0, 0, 1]

    def control(self, events, fault=Faults(), *, override=False):
        result = control("standard", self.context, self.wiring, self.router, events, fault,
                         Faults(0, 1), override=override)
        self.assertEqual(result, reference("standard", self.context, 1563, self.router, events,
                                           fault, override=override))
        return result

    def test_each_physical_probe_is_outside_the_final_commit(self):
        body = PermitBody("standard", (0, 0), 0)
        permit = body.open()
        with patch.object(body._body, "_apply", wraps=body._body._apply) as apply:
            for position in range(4):
                self.assertTrue(body.probe(permit, position, Faults()))
            self.assertEqual(apply.call_count, 4)
            self.assertIsNone(body.confirm(permit, 0, 1))
            self.assertEqual(apply.call_count, 4)
            self.assertEqual(body.fire(permit), 1)
            self.assertIsNone(body.fire(permit))
            self.assertEqual(apply.call_count, 5)

    def test_revisions_revoke_at_probe_confirmation_and_commit(self):
        for boundary, failure in ((FIRST_PROBE + 2, "probe_revoked"), (CONFIRM, "confirm_revoked"),
                                  (COMMIT, "commit_revoked")):
            with self.subTest(boundary=boundary):
                result = self.control((Revision(0, boundary, (1, 0)),))
                self.assertEqual(result["history"][0]["failure"], failure)
                self.assertEqual(result["outcome"], 0)

    def test_unrelated_writes_preserve_permit_but_return_does_not_rearm(self):
        irrelevant = self.control((Revision(0, COMMIT, (0, 1)),))
        self.assertEqual(len(irrelevant["history"]), 1)
        restored = self.control((Revision(0, COMMIT, (1, 0)), Revision(0, COMMIT, (0, 0))))
        self.assertEqual(restored["history"][0]["failure"], "commit_revoked")
        self.assertEqual(restored["outcome"], 0)

    def test_proposal_is_rejected_on_wrong_model_instead_of_substituted(self):
        wrong = self.control((), override=True)
        self.assertEqual(wrong["status"], "exhausted")
        self.assertTrue(all(row["failure"] == "effect_mismatch" for row in wrong["history"]))

    def test_stress_and_exhaustive_scope(self):
        for events in stressed(self.context):
            for fault in (Faults(*positions) for positions in placements(8)):
                self.assertEqual(self.control(events, fault)["outcome"], 0)
        scripts = list(schedules((0, 0), COMMIT))
        self.assertEqual(len(scripts), 3577)
        self.assertEqual(len(set(scripts)), len(scripts))
        self.assertEqual(probe_matrix(execute=True), probe_matrix(execute=False))
