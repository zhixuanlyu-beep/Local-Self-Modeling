from copy import deepcopy
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_transfer import predict_frozen, separating_word, synthesize_prediction, verify_prediction
from local_self_modeling.task_transfer_study import delayed, fixture_cases


class TaskTransferTests(unittest.TestCase):
    def test_compression_can_prevent_transfer_at_same_probe_cost(self):
        report = fixture_cases()["equal_probe_cost"]
        self.assertTrue(report["one_step_belief_transfer"]["possible"])
        failed = report["one_step_class_transfer"]
        self.assertFalse(failed["possible"])
        self.assertEqual(failed["receipts"], [[0, 1], [0, 0]])

    def test_four_step_witness_and_unbounded_decode(self):
        task = delayed(4, "sense")
        cert = synthesize_prediction(task)
        self.assertEqual(separating_word(task, "quiet", "0"), ("step",) * 4)
        verify_prediction(task, cert)
        full = cert["partitions"][-1]["0"]
        self.assertEqual(predict_frozen(task.commands, cert, 4, full, ("step",) * 7), [0, 0, 0, 1, 1, 1, 1])
        coarse = cert["partitions"][1]["0"]
        with self.assertRaises(ValueError):
            predict_frozen(task.commands, cert, 1, coarse, ("step",) * 4)

    def test_verifier_rejects_false_stabilization_and_tampered_machine(self):
        task = delayed(2, "sense")
        cert = synthesize_prediction(task)
        too_short = deepcopy(cert)
        too_short["partitions"].pop()
        with self.assertRaises(EvidenceError):
            verify_prediction(task, too_short)
        row = cert["machine"][0]
        row[0] = (42, row[0][1])
        with self.assertRaises(EvidenceError):
            verify_prediction(task, cert)


if __name__ == "__main__":
    unittest.main()
