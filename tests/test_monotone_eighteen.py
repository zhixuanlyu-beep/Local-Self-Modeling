from unittest import TestCase

from local_self_modeling.active_monotone_eighteen import STUDY,Dense,base
from local_self_modeling.query_policy import source


class EighteenTests(TestCase):
    def test_distinct_second_responses(self):
        nodes = [[5+2*i,6+2*i,9 if i==1 else 6] for i in range(7)]
        nodes += [[1,20,t] for t in (0,2,8,10,5,7,13,15)]
        nodes += [[20,21,6],[1,0,4],[1,0,1]]
        for socket in (0,1):
            case = "graft",socket,nodes,[socket,17,15,0]
            for d in (0,1):
                row = base.witness(case,d,Dense)
                self.assertEqual(row["sizes"][:2],[16,16])
                base.replay(case,row,d)

    def test_table_independent_of_query(self):
        # Full 13-node cone with a depth-one parent repeated at depth two.
        nodes = [[5+2*i,6+2*i,6] for i in range(7)]
        nodes += [[1,20,t] for t in range(8)]
        nodes += [[20,21,6],[1,0,4],[1,0,1]]
        nodes[2][0] = 5
        case = "repeated",0,nodes,[0,17,15,0]
        self.assertEqual(base.size(case[2:]),13)
        for d in (0,1):
            row = base.witness(case,d,Dense)
            base.replay(case,row,d)

    def test_paths(self):
        r = source(STUDY)
        self.assertEqual(len(r["paths"]),4488)
        self.assertEqual(len(r["codes"]),384)
        for p in r["paths"]:
            self.assertTrue(p["success"])
            self.assertLessEqual(len(p["edits"]),640)
            self.assertFalse(any(a&~b for a,b in zip(p["masks"],p["masks"][1:])))

    def test_all_publication_transitions(self):
        from itertools import product
        from local_self_modeling.active_monotone_decoder import tick
        from local_self_modeling.active_monotone_sharing import decoder

        for spec in source(STUDY)["codes"]:
            early,labels = spec["early"],spec["labels"]
            def label(s,r,q):
                return labels>>(4*s+2*r+q)&1
            if early is None and spec["circuit"]:
                continue
            if early is None:
                # Direct s,q route, inverting the first query output if
                # necessary so it can still provide first-tick zero.
                t = sum(label(s,0,q)<<(2*s+q) for s,q in product(range(2),repeat=2))
                cells = [[1,0,4],[4,0,12],[5,2,t^(15 if t&1 else 0)],
                         [6,0,3],[7,3,12 if t&1 else 3]]
            else:
                cells = [[0]*3 for _ in range(7)]
                first = 2 if early==0 else 1
                cells[0] = [1,0,4 if first==2 else 1]
                values = {(first>>s&1,r,q):label(s,r,q)
                          for s,r,q in product(range(2),repeat=3)}
                for i,k,x in decoder(7,list(range(7)),values,12):
                    if i<7:
                        cells[i][k] = x
            for s,r,q in product(range(2),repeat=3):
                one = tick(cells,[0]*len(cells),s)
                for state in [tick(cells,one,r)]+([one] if s==early else []):
                    result = tick(cells,tick(cells,tick(cells,state,q=q),q=q))
                    self.assertEqual(result[-1],label(s,r,q))
