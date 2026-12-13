from unittest import TestCase

from local_self_modeling.active_cell_carry import verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class CarryTests(TestCase):
    def test_joint_dependence_and_counterexample(self):
        report = read_validation(ROOT/"results/active-cell-carry.json.gz")
        rows = report["rows"]
        self.assertEqual([sum(bool(r["resets"][i]["idle"]) for r in rows)
                          for i in range(4)], [2,3,1,3])
        self.assertEqual([e["idle"] for e in rows[6]["resets"]], [4088,None,None,None])
        self.assertEqual([e["idle"] for e in rows[1]["resets"]], [63745,32118,61996,30107])
        self.assertEqual(verify(report), 301989888)

    def test_missing_failure(self):
        report = read_validation(ROOT/"results/active-cell-carry.json.gz")
        report["rows"].pop()
        with self.assertRaises(EvidenceError):
            verify(report)
