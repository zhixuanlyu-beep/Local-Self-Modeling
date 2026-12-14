from unittest import TestCase

from local_self_modeling.cycle_intersection import Audit, Learner, LEVELS, source


class IntersectionTests(TestCase):
    graph = {2:[3], 3:[2]}

    def test_different_phases_do_not_prove_a_missing_task(self):
        # 2 fails only in phase zero and 3 fails only in phase one.
        for cls in (Learner, Audit):
            agent = cls(self.graph, 0, LEVELS)
            for bit in (0,1,0)+(1,)*15:
                self.assertEqual(agent.step(bit), (False,False,False))
            self.assertEqual(agent.step(0), (False,False,False))
            # 3 now fails in phase zero too, completing the certificate.
            self.assertEqual(agent.step(0), (False,False,True))

    def test_evidence_can_span_many_successes(self):
        for cls in (Learner, Audit):
            agent = cls(self.graph, 0, LEVELS)
            agent.step(0)
            for _ in range(16*64):
                self.assertEqual(agent.step(1), (False,False,False))
            self.assertEqual(agent.step(0), (False,False,True))

    def test_rewrite_resets_lap(self):
        graph = {2:[3,4], 3:[2], 4:[2]}
        for seed in range(10):
            fast, audit = [cls(graph, seed, LEVELS) for cls in (Learner, Audit)]
            for bit in (0,0,0,1,1,0,0,0)*20:
                self.assertEqual(fast.step(bit),audit.step(bit))
                self.assertEqual(fast.site,audit.site)

    def test_all_pairs(self):
        rows = source("cycle-intersection")["runs"]
        self.assertEqual(len(rows),256)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual((a["mode"],b["mode"]),("unknown","given"))
            for key in ("seed","order","k","baseline"):
                self.assertEqual(a[key],b[key])
            for r in (a,b):
                self.assertLessEqual(r["attempts"],r["proofs"])
                self.assertEqual(all(t[0]==1022 for t in r["frozen"]["tasks"]),
                                 r["first"] is not None)
