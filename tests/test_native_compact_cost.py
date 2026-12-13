from unittest import TestCase

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.native_compact_cost import compose
from local_self_modeling.validation import read_validation


class CompactCostTests(TestCase):
    def test_cost_and_closure(self):
        graph = read_validation(ROOT/"results/native-compact-lowering.json.gz")
        cost = read_validation(ROOT/"results/native-compact-cost.json.gz")
        self.assertEqual(graph["diamonds"]["cases"],863)
        self.assertEqual(graph["ports"],70)
        self.assertEqual(graph["wiring"],graph["normal"])
        self.assertEqual(graph["assignments"],2**49)
        self.assertEqual(compose(graph,cost["erasures"]),cost["costs"])
        self.assertEqual(cost["observed"],{"fifo":237,"lifo":237})
        self.assertEqual(cost["discrepancies"],[])
        for terms in cost["costs"].values():
            self.assertEqual(terms["total"],21073)
        with self.assertRaises(EvidenceError):
            compose(graph,[3,4])
        graph["copies"].pop()
        with self.assertRaises(EvidenceError):
            compose(graph,[4,4])
