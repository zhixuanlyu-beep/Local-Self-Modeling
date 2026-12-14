from unittest import TestCase

from local_self_modeling.active_monotone_topology import STUDY, choose, expansions, partitions
from local_self_modeling.query_policy import source


class TopologyTests(TestCase):
    def test_census(self):
        report = source(STUDY)
        self.assertEqual(report["failures"],[])
        counts = report["counts"]
        self.assertEqual([counts[f"size_{i}"] for i in range(13,17)],[109810,4690,107,1])
        self.assertEqual(counts["release_steps"],3742)
        self.assertEqual(counts["ties"],59764)
        self.assertEqual(sorted(expansions()),sorted(partitions()))

    def test_repeated_parent_and_release(self):
        slots = list(range(16))
        slots[0] = 2
        self.assertEqual(choose(slots,False),6)
        self.assertEqual(choose(slots,True),6)
        slots[0] = 0
        slots[6],slots[12],slots[13] = 2,4,5
        self.assertEqual(choose(slots,False),7)
        self.assertEqual(choose(slots,True),7)
