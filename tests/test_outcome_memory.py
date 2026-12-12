from collections import Counter
from pathlib import Path
from random import Random
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.outcome_memory import Memory, attempt, evidence
from local_self_modeling.outcome_memory_reference import verify
from local_self_modeling.validation import read_validation


class OutcomeMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read_validation(Path(__file__).resolve().parents[1] / "results/outcome-memory.json.gz")

    def test_archive_independent_replay_and_corruption(self):
        self.assertEqual(verify(self.report), 96)
        generated = evidence()
        self.assertEqual(generated, self.report)
        generated["graphs"]["unique"]["rows"][0][3][0] -= 1
        with self.assertRaises(EvidenceError):
            verify(generated)

    def test_single_edit_learning_then_silent_change(self):
        m = Memory("unique")
        rng = Random(4)
        for expected in (0, 4, 12):
            self.assertEqual(m.freeze(), expected)
            m.update(attempt(0, m.freeze()), rng)
        self.assertEqual(m.locked, {0})
        m.update(attempt(1, m.freeze()), rng)
        self.assertEqual(m.address, 1)
        self.assertEqual(m.words[0], 12)

    def test_duplicate_trap_and_repair(self):
        unique = self.report["runs"][4]["stages"]
        duplicate = self.report["runs"][36]["stages"]
        self.assertEqual(duplicate[4]["words"], [12, 9, 6, 12])
        self.assertEqual(len(duplicate[4]["locked"]), 4)
        self.assertIsNone(duplicate[4]["first_perfect"])
        self.assertEqual(unique[4]["first_perfect"], 18)
        self.assertEqual(len(set(unique[4]["words"])), 4)
        self.assertTrue(all(not all(attempt(3, w)) for w in duplicate[4]["words"]))

    def test_timeout_preserved_and_distinct_from_unreachability(self):
        stage = self.report["runs"][31]["stages"][5]
        self.assertIsNone(stage["first_perfect"])
        address = stage["blocks"][-1][-1]
        self.assertTrue(all(attempt(stage["body"], stage["words"][address])))
        self.assertEqual(self.report["graphs"]["unique"]["counts"],
                         [2417024, 2417024, 2356832, 2417024])
        self.assertEqual(self.report["graphs"]["duplicates"]["counts"],
                         [2560000, 2558704, 2453440, 2558704])

    def test_no_fixed_meaning_of_address(self):
        frozen = self.report["frozen"]
        self.assertEqual(len({tuple(r["mapping"]) for r in frozen}), 24)
        self.assertEqual(Counter(row["masks"][0] for row in frozen), {1: 8, 2: 8, 3: 8})
        for row in frozen:
            self.assertEqual(row["successes"][0], 16)
            self.assertEqual(sorted(row["successes"][1:]), [0, 8, 8])
            for x, y, parity in row["predictions"]:
                self.assertEqual(x ^ y, parity)

    def test_within_block_drift_can_lock_a_model_of_neither_body(self):
        m = Memory("unique")
        m.words[0] = 6
        m.update(self.report["controls"]["mixed"], Random(0))
        self.assertEqual(m.locked, {0})
        self.assertFalse(any(all(attempt(b, m.freeze())) for b in (0, 3)))
