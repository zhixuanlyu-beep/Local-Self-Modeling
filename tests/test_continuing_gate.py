import unittest
from random import Random
from unittest.mock import Mock

from local_self_modeling import continuing_gate as engine
from local_self_modeling.continuing_gate_reference import replay, task_rows
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ContinuingGateTests(unittest.TestCase):
    def test_absorption_and_recovery(self):
        report = read_validation(ROOT / "results/continuing-gate.json.gz")
        for arm, wrong, both in zip(report["arms"], (1197120, 0), (0, 28), strict=True):
            self.assertEqual(sum(row["correct"] for row in arm["census"]), 320)
            self.assertEqual(sum(row["incorrect"] for row in arm["census"]), wrong)
            self.assertEqual(sum(all(e["entry"] for e in r["epochs"]) for r in arm["runs"]), both)
        rows = task_rows()
        winners = {i for i, row in enumerate(rows) if row == bytes([1])*16}
        for arm in report["arms"]:
            self.assertEqual(replay(rows, arm["guarded"], 1, winners), arm["runs"][1])
        self.assertEqual(engine.run(1, True, *engine.outcomes()), report["arms"][1]["runs"][1])

    def test_silence_and_release(self):
        rng = Mock()
        rng.randrange.side_effect = [20, 18]
        word, hold = 0, 0
        for _ in range(3):
            word, hold, _ = engine.transition(word, hold, False, False, rng)
        self.assertEqual((word, hold), (5<<18, 1))
        self.assertEqual(engine.transition(word, hold, False, False, rng), (word, 1, 255))
        for bit in range(4):
            rng = Mock()
            rng.randrange.return_value = bit
            after, latch, token = engine.transition(word, hold, False, True, rng)
            self.assertEqual((after, latch, token), (word ^ (1<<(18+bit)), 1, 22+bit))
        self.assertEqual(engine.transition(15<<18, 1, True, True, Random(0)), (15<<18, 1, 255))
