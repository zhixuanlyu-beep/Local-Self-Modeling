from unittest import TestCase

from local_self_modeling.cycle_memory import LEVELS, replay, run, source
from local_self_modeling.cycle_receipts import expanded


class ReceiptTests(TestCase):
    def test_exact_small_states(self):
        data = source("cycle-receipts")
        self.assertEqual(sum(r["states"] for r in data["small"]),646)
        self.assertEqual(sum(r["sure"] for r in data["small"]),376)
        for k in (1,2):
            for g in ([[1,2],[0],[0]],[[1,2],[0,2],[0,1]]):
                self.assertEqual(expanded(g,k,False),expanded(g,k,True))
        self.assertFalse(any(r["first"] for r in data["runs"]))

    def test_one_shared_solution_can_hide_a_bad_cycle(self):
        graph = {2:[3],3:[4,2],4:[3]}
        feedback = [bytes([0,0,255,0,0])]*16
        data = run(graph,feedback,[0]*100,1,1,1)
        self.assertEqual(data["switches"],100)
        self.assertEqual(data["edits"],0)
        self.assertEqual(data["frozen"]["tasks"][0][0],1)

    def test_unobservable_counterexample(self):
        graph = {2:[3],3:[2]}
        feedback = [bytes([0,0,1,255])]*16
        # Only context 0 is observed. Position 2 is never fully correct.
        for fn in (run,replay):
            data = fn(graph,feedback,[0]*20,0,1,1)
            self.assertEqual(data["premature"],20)
            self.assertEqual(data["end"],2)

    def test_baseline_and_aligned_stability(self):
        old = {(r["k"],r["seed"]):r for r in source("cycle-receipts")["runs"]}
        rows = source("cycle-memory")["runs"]
        self.assertEqual(len(rows),len(LEVELS)**2*16)
        for r in rows:
            if r["h"]==1:
                baseline = old[r["k"],r["seed"]]
                self.assertEqual({k:r[k] for k in baseline},baseline)
            if r["h"]<=r["k"]:
                self.assertEqual((r["later"],r["losses"]),(0,0))

    def test_delayed_erasure_can_destroy_a_correct_cycle(self):
        graph = {2:[3,4],3:[4,2],4:[2,3]}
        rows = [bytes([0,0]+[255 if j==i%3 else 0 for j in range(3)]) for i in range(16)]
        for fn in (run,replay):
            good = fn(graph,rows,[0]*8,7,1,1)
            lost = fn(graph,rows,[0]*8,7,1,2)
            self.assertEqual(good["frozen"]["cycles"],[[2,3,4]])
            self.assertEqual(lost["frozen"]["cycles"],[[2,4]])
