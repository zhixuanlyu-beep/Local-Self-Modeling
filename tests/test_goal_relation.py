from collections import Counter
from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.goal_relation import command, evidence, goals, update
from local_self_modeling.goal_relation_reference import verify
from local_self_modeling.validation import read_validation


class GoalRelationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read_validation(Path(__file__).resolve().parents[1] / "results/goal-relation.json.gz")

    def test_replay_and_forgery(self):
        self.assertEqual(verify(self.report), 2704)
        generated = evidence()
        self.assertEqual(generated, self.report)
        generated["ranks"][0][0] = 1
        with self.assertRaises(EvidenceError):
            verify(generated)

    def test_stale_recovery_bound(self):
        self.assertEqual(Counter(t for row in self.report["ranks"] for t in row),
                         {0: 64, 1: 192, 2: 1040, 3: 1408})
        self.assertTrue(all(row[0] == 2 for row in self.report["ranks"]))

    def test_repeat_cannot_certify_and_failure_withdraws(self):
        single = update(0, 0, 0, True)
        self.assertEqual(goals(single), (1,))
        self.assertEqual(update(single, 0, 0, True), single)
        learned = update(single, 1, 0, False)
        self.assertEqual(command(learned, 1), 1)
        withdrawn = update(learned, 1, 1, False)
        self.assertLess(withdrawn, 5)
        self.assertEqual(command(update(withdrawn, 0, 0, True), 1), 0)

    def test_frozen_and_assumed_relations(self):
        baseline = self.report["locked_complement"]
        self.assertEqual([b for b, (x, y) in enumerate(baseline) if b == x + 4 * y],
                         [3, 6, 9, 12])
        for item in self.report["frozen"]:
            self.assertEqual(item["scores"], [4, 3, 3, 2])
        self.assertEqual([s[-1] for s in self.report["mixed_history"]], [1, 8, 2, 10])
