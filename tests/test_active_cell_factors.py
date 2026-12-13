from unittest import TestCase

from local_self_modeling.active_cell_factors import verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class FactorTests(TestCase):
    def test_history_and_window(self):
        report = read_validation(ROOT/"results/active-cell-factors.json.gz")
        for row in report["rows"]:
            endpoints = row["resets"]
            self.assertEqual(len(endpoints), 16)
            self.assertEqual(endpoints[:8], endpoints[8:])
            if row["rule"]=="empty-wide" and row["seed"]==1:
                self.assertEqual(row["minimal"], [2])
                for bits, epoch in enumerate(endpoints):
                    self.assertEqual(epoch["idle"], None if bits&2 else 11220 if bits&1 else 4088)
            elif row["rule"]=="hard" and row["seed"]==16:
                self.assertEqual(row["minimal"], [0])
            else:
                self.assertEqual(row["minimal"], [])
        report["rows"].pop()
        with self.assertRaises(EvidenceError):
            verify(report)
