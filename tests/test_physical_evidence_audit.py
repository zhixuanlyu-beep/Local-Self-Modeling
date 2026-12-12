import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.physical_evidence_audit import ROOT, evidence, summarize, verify
from local_self_modeling.validation import read_validation


class PhysicalEvidenceAuditTests(unittest.TestCase):
    def test_archive_and_enumeration(self):
        report = read_validation(ROOT / "results/physical-evidence-audit.json.gz")
        self.assertEqual(report, evidence())
        self.assertEqual(verify(report), 768)
        self.assertTrue(report["local_beats_global_ceiling"])
        self.assertEqual(report["methods"]["global_residual"]["ceiling"], 171)
        self.assertEqual(report["methods"]["trial_clock"]["paired"]["01"], 12)

    def test_conflict_and_relabeling(self):
        labels = ["10", "10", "01"]
        result = summarize([3, 4, 8], ["00"] * 3, labels, labels)
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["ceiling"], 2)
        self.assertEqual(result["conflicts"], {"00": {"10": 3, "01": 8}})

    def test_tampering(self):
        for field, value in (("ceiling", 208), ("conflicts", {}), ("correct", 193.0)):
            report = evidence()
            report["methods"]["local"][field] = value
            with self.assertRaises(EvidenceError):
                verify(report)
