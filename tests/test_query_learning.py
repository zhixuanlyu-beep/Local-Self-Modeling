from unittest import TestCase

from local_self_modeling.query_acquisition import advance, cycle, scan, source
from local_self_modeling.query_ring import recursive, ring, successor


class QueryLearningTests(TestCase):
    def test_cyclic_search(self):
        a = cycle()
        self.assertEqual(a,cycle(True))
        self.assertEqual((len(a),len(set(a))),(1030,1022))
        for d in range(1,11):
            words = ring(d)
            self.assertEqual(words,recursive(d))
            self.assertEqual(set(words),{bin(i)[3:] for i in range(2,2**(d+1))})
        for bad in (0,1,1024):
            with self.assertRaises(ValueError):
                successor(bad,9)

    def test_only_receipts(self):
        for mask in range(256):
            bits = [(mask>>i)&1 for i in range(8)]
            self.assertEqual(advance(1029,bits,1030),1029 if mask==255 else 0)
        for i in (False,True):
            self.assertEqual(scan([240,15],0,0,i),(1,0))
            self.assertEqual(scan([240,15],0,15,i),(2,1))
            self.assertEqual(scan([240,15],1,6,i),(2,None))

    def test_budget_and_reuse(self):
        data = source("query-acquisition")
        rings = source("query-ring")["runs"]
        hits = restores = beyond = 0
        for a,b in zip(data["runs"],rings,strict=True):
            for old,(first,second) in zip(a["tests"],b["tests"],strict=True):
                self.assertEqual(old["phase"] is None,first[1] is None)
                if first[1] is not None:
                    hits += 1
                    self.assertEqual(second[1] is None,old["reversal"][1] is None)
                    restores += second[1] is not None
                else:
                    self.assertEqual(first[0],1022)
                    beyond += old["reachable"]
        self.assertEqual((hits,restores,beyond),(1093,694,10))
        self.assertEqual([r[3:] for r in data["transfers"] if r[0]==6],
                         [[62,476],[209,2506],[174,1540],[521,7832]])
