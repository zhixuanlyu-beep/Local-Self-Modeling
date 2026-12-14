from collections import Counter
from unittest import TestCase

from local_self_modeling.active_monotone_fold import STUDY, cases, replay, witness
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.query_policy import source


class FoldTests(TestCase):
    def test_archive(self):
        rows = source(STUDY)["paths"]
        self.assertEqual(len(rows),4360)
        self.assertEqual(Counter(len(r["ends"]) for r in rows),{2:1536,1:1280,0:1544})
        self.assertTrue(all(r["success"] and len(r["edits"])<=320 for r in rows))

    def test_mixed_and_tampering(self):
        checked = 0
        for c in cases(True):
            if c[0]!="mixed":
                continue
            for d in (0,1):
                row = witness(c,d)
                self.assertEqual(row["sizes"],[16,15,14])
                replay(c,row,d)
                row["masks"][0] ^= 1
                with self.assertRaises(EvidenceError):
                    replay(c,row,d)
            checked += 1
            if checked==2:
                break
        self.assertEqual(checked,2)

    def test_overlapping_branches_and_one_vacancy(self):
        from local_self_modeling.active_monotone_fold import PAIRS, fold, layout, size

        rows = source(PAIRS)["paths"]
        self.assertEqual(len(rows),5128)
        self.assertEqual(sum(r["sizes"]==[14,14,13] for r in rows),768)
        self.assertTrue(all(r["success"] and len(r["edits"])<=384 for r in rows))
        tight = 0
        for case in cases(False,20):
            p = case[2:]
            if size(p)!=16:
                continue
            _,_,_,outside,_ = layout(*p)
            if 3 in outside and (outside[3],2,15) in list(fold(p)):
                tight += 1
                if tight==1:
                    replay(case,witness(case,0),0)
        self.assertEqual(tight,90)

    def test_release_alias(self):
        from local_self_modeling.active_monotone_alias import ALIAS, SIGN, cases, legacy
        for study,changed in ((ALIAS,0),(SIGN,384)):
            rows = source(study)["runs"]
            self.assertEqual(sum(r["legacy"] is not None for r in rows),512)
            self.assertEqual(sum(r["legacy"] is not None and r["legacy"]["task"] is not None
                                 for r in rows),changed)
            c = next(cases(study,True))
            self.assertEqual(legacy(c,True),rows[0]["legacy"])
            replay(c,rows[0]["guarded"][0],0)
        self.assertEqual(rows[0]["legacy"]["before"][1],[1])
        self.assertEqual(rows[0]["legacy"]["after"][1],[])
