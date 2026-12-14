from collections import Counter
from unittest import TestCase

from local_self_modeling.cycle_inference import LEVELS, Observer, ReplayObserver, source
from local_self_modeling.cycle_holdout import Serial, SerialAudit


class InferenceTests(TestCase):
    def test_ambiguous_history(self):
        for cls in (Observer,ReplayObserver):
            for mode in ("length","phases"):
                tracker = cls(mode)
                # An unchanging complementary task can reject every attempt.
                for _ in range(1024):
                    self.assertEqual(tracker(2,0),1)
                self.assertEqual(tracker.live,list(LEVELS))

    def test_length_and_phase_boundaries(self):
        for cls in (Observer,ReplayObserver):
            tracker = cls("length")
            for t in range(1,241):
                self.assertEqual(tracker(2,1),next(k for k in LEVELS if 15*k>=t))
            self.assertEqual(tracker(2,1),64)
            tracker = cls("phases")
            for word in (2,3)*8:
                self.assertEqual(tracker(word,1),1)
            self.assertEqual(tracker.live,list(LEVELS))

    def test_wait_for_resynchronization(self):
        for cls in (Serial,SerialAudit):
            for mode in ("prefix","anchor"):
                t = cls(mode)
                for _ in range(16):
                    t(2,1)
                self.assertEqual(len(t.events),1)
                for _ in range(80):
                    self.assertEqual(t(2,1),4)
                t(2,0)
                for _ in range(61):
                    t(3,1)
                self.assertEqual([x[1] for x in t.events],[1,4])

    def test_held_out_and_counterfactuals(self):
        for name,expected in (("cycle-inference",128),("cycle-holdout",192)):
            rows = source(name)["runs"]
            self.assertEqual(len(rows),expected)
            self.assertEqual(set(Counter((x["mode"],x["k"]) for x in rows).values()),{16})
            for r in rows:
                self.assertLessEqual(r["h"],r["k"])
                self.assertNotIn(r["k"],[e[1] for e in r["events"]])
                self.assertEqual(r["later"],0)
                if name=="cycle-holdout":
                    self.assertEqual(sorted(r["order"]),list(range(16)))
                    self.assertIn(r["seed"],range(100,116))
