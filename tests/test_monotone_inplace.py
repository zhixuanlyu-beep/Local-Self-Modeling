from unittest import TestCase

from local_self_modeling.active_monotone_inplace import (
    Compression, STUDY, base, cases, local_checks,
)
from local_self_modeling.query_policy import source


class InPlaceTests(TestCase):
    def test_no_free_cell(self):
        case = next(c for c in cases(True) if c[:2]==("tree",7))
        for d in (0,1):
            row = base.witness(case,d,Compression)
            self.assertEqual(row["sizes"],[16,15,14,13,12])
            base.replay(case,row,d)

    def test_all_canonical_rewrites(self):
        checks = local_checks(True)
        self.assertEqual(checks,local_checks(False))
        self.assertEqual(sum(checks["signatures"].values()),23*23*16)
        self.assertEqual(len(checks["allocations"]),16)

    def test_no_query_shortcut(self):
        kind,seed,cells,ports = next(c for c in cases(True) if c[:2]==("tree",7))
        for i in (3,4,5):
            cells[i][0] = cells[i][1]
        case = kind,seed,cells,ports
        self.assertEqual(base.size(case[2:]),13)
        self.assertNotIn(None,base.expansion(*case[2:]))
        for d in (0,1):
            row = base.witness(case,d,Compression)
            self.assertEqual(row["ends"],[])
            base.replay(case,row,d)

    def test_repeated_root_and_budget(self):
        rows = source(STUDY)["paths"]
        self.assertEqual(len(rows),6792)
        self.assertEqual(sum(r["sizes"]==[13,13,13,12] for r in rows),128)
        self.assertTrue(all(r["success"] and len(r["ends"])<=4
                            and len(r["edits"])<=512 for r in rows))
