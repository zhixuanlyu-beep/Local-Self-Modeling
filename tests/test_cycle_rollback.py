from random import Random
from unittest import TestCase

from local_self_modeling.cycle_rollback import LengthAudit, LengthLearner, LEVELS, STUDY, source


class RollbackTests(TestCase):
    def test_only_restore_from_anchor_after_proof(self):
        graph = {2:[3,4],3:[4,2],4:[2,3]}
        total = 0
        for seed in range(16):
            a,b = (cls(graph,seed,LEVELS) for cls in (LengthLearner,LengthAudit))
            rng = Random(seed)
            for _ in range(256):
                bit = rng.randrange(2)
                old = a.site
                pending = a.undo is not None
                self.assertEqual(a.step(bit), b.step(bit))
                self.assertEqual(a.site,b.site)
                self.assertEqual(a.restores,b.restores)
                if pending and not bit:
                    self.assertEqual(old,a.anchor)
                    self.assertFalse(a.permit)
                if a.undo is not None:
                    self.assertEqual(a.site,a.anchor)
                    self.assertEqual(a.length,2)
                    self.assertTrue(a.permit)
            total += a.restores
        self.assertGreater(total,0)

    def test_pairs(self):
        rows = source(STUDY)["runs"]
        self.assertEqual(len(rows),192)
        for r in rows:
            a,c = r["arm"],r["control"]
            self.assertEqual((a["seed"],a["k"]),(c["seed"],c["k"]))
            self.assertLessEqual(a["restores"],a["attempts"])
            self.assertLessEqual(a["edits"],a["attempts"]+a["restores"])
            self.assertEqual(a["first"] is not None,
                             all(t[0]==1022 for t in a["frozen"]["tasks"]))
