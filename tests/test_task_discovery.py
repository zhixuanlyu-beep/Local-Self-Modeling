import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_discovery import ReceiptModel, discover_model
from local_self_modeling.task_discovery_study import disagreement, period_pair, verify_model


class TaskDiscoveryTests(unittest.TestCase):
    def test_unknown_receipts_and_loose_bound(self):
        commands = ("stay", "next")
        body = ReceiptModel(commands, (((9, 0), (-4, 1)), ((5, 1), (-4, 0))))
        learned = discover_model(commands, 3, body.predict)
        verify_model(body, learned, 3)
        self.assertEqual(learned.predict(("next", "stay") * 4), (-4, 5, -4, 9) * 2)
        self.assertEqual(len(learned.transitions), 2)

    def test_inconsistent_prefixes_after_reset_are_rejected(self):
        def unrepeatable_query(word):
            return (int(word[-1] == "a"), 0, 0)

        with self.assertRaisesRegex(EvidenceError, "shared prefix"):
            discover_model(("a", "b"), 2, unrepeatable_query)

    def test_smaller_declared_bound_can_fit_data_and_still_fail_later(self):
        left, right = period_pair(2)
        self.assertEqual(disagreement(left, right), ("tick",) * 3)
        self.assertEqual(discover_model(left.commands, 1, left.predict), discover_model(right.commands, 1, right.predict))
        self.assertNotEqual(discover_model(left.commands, 2, left.predict), discover_model(right.commands, 2, right.predict))

    def test_empty_command_interface_has_one_behavior(self):
        def unexpected_query(word):
            self.fail(f"empty interface queried {word}")

        learned = discover_model((), 3, unexpected_query)
        self.assertEqual(learned, ReceiptModel((), ((),)))


if __name__ == "__main__":
    unittest.main()
