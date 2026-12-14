from unittest import TestCase

from local_self_modeling.erosion_permission_bound import source
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.native_query_ring import (
    ISSUED, Register, body, exhaustive, inspect, successor_map, winners,
)


class NativeQueryTests(TestCase):
    def test_issued_before_receipts(self):
        graph,out = Register.graph()
        self.assertEqual([out[k] for k in ISSUED],list(Register.state))
        self.assertEqual(len(graph.gates),368)
        self.assertEqual(exhaustive()["cases"],1022*256)
        self.assertEqual(set(successor_map()),set(range(2,1024)))

    def test_reversal_and_closed_cycle(self):
        data = source("native-query-ring")
        self.assertEqual(data["domain"],exhaustive())
        for key,orders in data["runs"].items():
            for order,run in orders.items():
                transfer = key=="transfer"
                args = data["costs"][order],data["orders"][order],transfer
                inspect(run,*args)
                self.assertEqual(run["ends"],[2,525] if transfer else [1038])
                rows = run["records"]
                if transfer:
                    self.assertEqual(rows[-1][:4],[385,255,1,385])
                else:
                    self.assertEqual({x[0] for x in rows},set(range(2,1024)))
                for k in (0,1,2,3,6,8):
                    rows[0][k] ^= 1
                    with self.assertRaises(EvidenceError):
                        inspect(run,*args)
                    rows[0][k] ^= 1

    def test_receipts_from_actions(self):
        row = next(x for x in winners() if len(x["cells"])==5 and x["seed"]==161)
        for f in range(16):
            for code in (2,4,256,385,1023):
                self.assertEqual(body(row,code,f),body(row,code,f,True))
        self.assertEqual(body(row,2,6),255)
        self.assertEqual(body(row,2,9),0)
