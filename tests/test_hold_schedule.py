from math import factorial
from unittest import TestCase

from local_self_modeling import hold_schedule as schedule
from local_self_modeling.hold_recurrence import match
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ScheduleTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read_validation(ROOT / "results/hold-schedule.json.gz")

    def test_multiplicities(self):
        n = factorial(16)
        self.assertEqual(sum(r["orders"] for r in self.report["orders"]), n)
        self.assertEqual(sum(r["pairs"] for r in self.report["boundary"]), n*n)
        self.assertEqual(self.report["boundary"], schedule.boundary())
        first, second = self.report["stationary"]
        self.assertEqual(first["affected"], 4*factorial(8)**2)
        self.assertEqual((second["affected"], second["wrong"]), (0, 0))

    def test_locks(self):
        trace = schedule.alternate([0])
        self.assertEqual(trace, self.report["alternating"])
        self.assertEqual(trace[0][4:6], [20, 18])
        self.assertEqual(trace[1:], [row[:2]+[0,0,255,255,5<<18,1] for row in trace[1:]])
        self.assertEqual(trace[1:16], trace[17:32])

    def test_long_gap(self):
        witness = self.report["longest"]
        for offset in (0, 16):
            self.assertEqual(sorted(witness["cycle"][offset:offset+16]), list(range(16)))
        self.assertEqual(schedule.gaps(witness["replies"][:16]), (1,9))
        self.assertEqual(schedule.gaps(witness["replies"]), (1,17))
        self.assertTrue(all(0 in r for r in witness["matches"][:-1]))
        self.assertEqual(witness["matches"][-1], [1]*32)
        for bit, history in ((1, 65536), (0, 65535)):
            self.assertEqual(match(history, bit, 16, False), 0)
            self.assertEqual(match(history, bit, 17, False), 1)
