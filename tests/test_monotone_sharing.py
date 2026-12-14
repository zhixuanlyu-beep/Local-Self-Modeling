from collections import Counter
from unittest import TestCase

from local_self_modeling.active_monotone_sharing import STUDY, cases, construct, old, witness
from local_self_modeling.query_policy import source


class SharingTests(TestCase):
    def test_allocation_regressions(self):
        for case in cases(False):
            kind, seed = case[:2]
            if (kind,seed) in (("tree",7),("query",1)):
                self.assertTrue(witness(case,0,1)["exhausted"])
                self.assertEqual(witness(case,0,2)["exhausted"],kind=="query")
                for drift in (0,1):
                    row = witness(case,drift)
                    self.assertFalse(row.pop("exhausted"))
                    self.assertTrue(row["success"])
                    old.replay(case,row,drift)
            if (kind,seed)==("tree",7):
                break

    def test_polarities_and_extra_width(self):
        for kind,seed,cells,ports in cases(False):
            if kind=="random" and seed<8:
                for n in (22,23,28):
                    case = kind,seed,cells+[[0,0,0]]*(n-22),ports
                    for drift in (0,1):
                        row = witness(case,drift)
                        self.assertFalse(row.pop("exhausted"))
                        self.assertTrue(row["success"])
                        old.replay(case,row,drift)
            if kind!="random" or seed>=8:
                break

    def test_capacity(self):
        with self.assertRaises(ValueError):
            list(construct(([[0,0,0]]*21,[0]*4),0))

    def test_repaired_archive(self):
        for suffix,counts in (("",{"tree":180,"query":740}),("-repair",{"query":740}),("-flex",{})):
            paths = source(STUDY+suffix)["paths"]
            self.assertEqual(len(paths),4104)
            self.assertEqual(Counter(x["kind"] for x in paths if x["exhausted"]),counts)
            for path in paths:
                self.assertNotEqual(path["success"],path["exhausted"])
                self.assertLessEqual(len(path["edits"]),256)
                self.assertFalse(any(a & ~b for a,b in zip(path["masks"],path["masks"][1:])))
