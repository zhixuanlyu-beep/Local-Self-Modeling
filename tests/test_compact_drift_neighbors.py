from unittest import TestCase

from local_self_modeling.compact_drift_neighbors import neighbors,verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class DriftTests(TestCase):
    def test_direct_and_indirect(self):
        report = read_validation(ROOT/"results/compact-drift-neighbors.json.gz")
        parent = read_validation(ROOT/"results/active-cell-compact.json.gz")
        first = parent["groups"][0]["runs"][15]["epochs"][0]
        self.assertEqual(neighbors(first,116,True),report["rows"][0]["masks"])
        self.assertEqual(report["rows"][0]["direct"],[65,88,90,91,92,94])
        for row in report["rows"]:
            self.assertEqual(row["first_update"] is None, bool(row["direct"]))
            if row["direct"]:
                self.assertIn(row["first_accepted"][1],row["direct"])
                self.assertEqual(row["first_accepted"],row["first_perfect"])
            else:
                self.assertLess(row["first_update"][0],row["first_accepted"][0])
        report["rows"].pop(1)
        with self.assertRaises(EvidenceError):
            verify(report)
