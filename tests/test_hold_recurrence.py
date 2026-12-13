from random import Random
from unittest import TestCase
from unittest.mock import Mock

from local_self_modeling import hold_recurrence as engine, hold_recurrence_reference as audit
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class HoldRecurrenceTests(TestCase):
    def test_wrong_lag_lock_from_blank(self):
        rng = Mock()
        rng.randrange.side_effect = [22, 23, 24, 20, 18]
        word = hold = history = 0
        for t in range(40):
            bit = engine.reply(word, t % 16)
            matched = engine.match(history, bit, 1+(word>>22), True)
            history = (2*history+bit) & engine.FULL
            for x in (0, matched):
                word, hold, _ = engine.pulse(word, hold, x, rng)
            if t >= 2:
                self.assertEqual((word, hold), ((7<<22)+(5<<18), 1))
                self.assertEqual(history == engine.history_at(word, (t+1)%16), t >= 7)
        self.assertEqual(rng.randrange.call_count, 5)

    def test_window_and_reopening(self):
        for port, threshold in enumerate((9, 5)):
            for w in range(1, 17):
                symbols = engine.stationary_symbols(port, w, False)
                self.assertEqual(symbols, {1} if w >= threshold else {0, 1})
                for gate in range(8, 12):
                    word = ((w-1)<<22)+(gate<<18)+port
                    self.assertEqual(engine.pulse(word, 1, 1, Random(0)), (word, 1, 255))
                    self.assertEqual(engine.pulse(word, 1, 0, Random(0))[1], 0)

    def test_evidence(self):
        report = read_validation(ROOT / "results/hold-recurrence.json.gz")
        good, missing = engine.outcomes()
        for lag, arm in enumerate(report["arms"]):
            rows = engine.census(good, lag)
            self.assertEqual(rows, arm["census"])
            self.assertEqual(sum(r["incorrect"] for r in rows), (0, 211264)[lag])
            signatures = {(r["port"], r["width"]):set(r["symbols"]) for r in rows}
            self.assertEqual(engine.run(0, lag, good, missing, signatures), arm["runs"][0])
        report["arms"].pop()
        with self.assertRaises(EvidenceError):
            audit.verify(report)
