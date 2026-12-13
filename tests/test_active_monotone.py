from collections import Counter
from unittest import TestCase

from local_self_modeling.active_monotone import cases, replay, witness
from local_self_modeling.erosion_permission_bound import source
from local_self_modeling.evidence import EvidenceError


class MonotoneTests(TestCase):
    def test_all_prior_losses_repaired(self):
        old = source("active-monotone")["paths"]
        new = source("active-monotone-repair")["paths"]
        self.assertEqual(len(new),1412)
        self.assertEqual(Counter(r["kind"] for r in old if not r["success"]),
                         {"internal":33,"random":13})
        for a,b in zip(old,new,strict=True):
            self.assertEqual((a["kind"],a["seed"],a["masks"][0]),
                             (b["kind"],b["seed"],b["masks"][0]))
            self.assertTrue(b["success"])
            self.assertEqual(b["masks"][-1],65535)
            self.assertLessEqual(len(b["edits"]),200)
            self.assertTrue(all(not x & ~y for x,y in zip(b["masks"],b["masks"][1:])))

    def test_release_and_polarity(self):
        for early in range(4):
            for n in (28,37):
                nodes = [[1,0,(early&1)+2*(early&2)], [1,0,3], [1,0,12], [3,4,6]]
                case = "release",early,nodes+[[0,0,0]]*(n-4),[1,2,0,3]
                for drift in (0,1):
                    r = witness(case,drift)
                    self.assertEqual(r["early"],early)
                    self.assertTrue(r["success"])
                    replay(case,r,drift)

    def test_live_command_and_tampering(self):
        case = next(c for c in cases(False) if c[:2]==("random",39))
        bad = witness(case,repair=False)
        self.assertFalse(bad["success"])
        replay(case,bad)
        r = witness(case)
        self.assertTrue(r["success"])
        replay(case,r)
        with self.assertRaises(EvidenceError):
            replay(case,dict(r,edits=r["edits"]+[0]))
        r["masks"][1] ^= 1
        with self.assertRaises(EvidenceError):
            replay(case,r)
