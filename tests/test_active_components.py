import unittest

from local_self_modeling.active_cell_components import evidence
from local_self_modeling.active_cell_components_reference import verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ComponentTests(unittest.TestCase):
    def test_closed(self):
        archive = read_validation(ROOT / "results/active-cell-components.json.gz")
        self.assertEqual(evidence(), archive)
        self.assertEqual(verify(archive), 818032)
        archive["searches"][0]["from_blank"].pop()
        with self.assertRaises(EvidenceError):
            verify(archive)
        archive["searches"].clear()
        with self.assertRaises(EvidenceError):
            verify(archive)
