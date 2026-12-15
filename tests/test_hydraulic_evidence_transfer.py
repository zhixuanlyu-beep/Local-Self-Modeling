import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from local_self_modeling.hydraulic_evidence_transfer import fit, majority, records


class HydraulicEvidenceTransferTest(unittest.TestCase):
    def test_fit_separates_directions_and_refuses_one_class(self):
        data = [(1,0,0,(1,3,4)), (2,1,1,(2,1,4))]
        p = fit(data)
        self.assertEqual(p((2,2.9,4)),(1,0,0))
        self.assertEqual(majority((1,0,1)),1)
        with self.assertRaisesRegex(ValueError,"both target labels"):
            fit(data[:1])

    def test_wrong_archive_and_static_result_consistency(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp)/"untrusted.zip"
            bad.write_bytes(b"not fixture bytes")
            with self.assertRaisesRegex(ValueError,"checksum mismatch"):
                records(bad)
        path = Path(__file__).resolve().parents[1]/"results/hydraulic-evidence-transfer.json"
        j = json.loads(path.read_text())
        self.assertEqual(sum(j["totals"]["distinct_clean"].values()),729)
        self.assertEqual(j["totals"]["distinct_clean"],j["totals"]["copies_clean"])
        self.assertEqual(len(j["folds"]),36)
        self.assertEqual(j["unanimous_wrong_example"]["votes"],[0,0,0])
        self.assertEqual(j["unanimous_wrong_example"]["label"],1)
