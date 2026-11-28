import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.task_revision import RevisionContract, RevisionObserver
from local_self_modeling.task_revision_study import checked, signature


class TaskRevisionTests(unittest.TestCase):
    profiles = ((0, 0), (0, 1))

    def test_a_quiet_physical_run_can_still_be_unidentifiable(self):
        silent = RevisionContract(self.profiles, (1,), 1, "silent")
        result = checked(silent)
        self.assertEqual(signature(result), ((False, None), (False, None)))
        observer = RevisionObserver(silent)
        self.assertTrue(all(observer.observe((1, 0, -1)) is None for _ in range(10)))

    def test_marker_revokes_an_old_readout_then_next_receipt_recovers_current(self):
        observer = RevisionObserver(RevisionContract(self.profiles, (1,), 1, "marker"))
        self.assertEqual(observer.observe((1, 0, 0)), (0, 0))
        self.assertIsNone(observer.observe((1, 0, 1)))
        self.assertEqual(observer.observe((1, 1, 0)), (0, 1))

    def test_recovery_and_permanent_knowledge_are_separate(self):
        marked = RevisionContract(self.profiles, (1,), 1, "marker")
        complete = RevisionContract(self.profiles, (1,), 1, "value")
        self.assertEqual(signature(checked(marked)), ((False, 2), (True, 1)))
        self.assertEqual(signature(checked(complete)), ((True, 1), (True, 1)))
        observer = RevisionObserver(complete)
        self.assertEqual(observer.observe((1, 0, 1)), (0, 1))
        with self.assertRaisesRegex(EvidenceError, "contradicts"):
            observer.observe((1, 1, 0))


if __name__ == "__main__":
    unittest.main()
