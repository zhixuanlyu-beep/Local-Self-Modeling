import unittest
from copy import deepcopy

from local_self_modeling.active_cell_detours import evidence
from local_self_modeling.active_cell_detours_reference import verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class DetourTests(unittest.TestCase):
    def test_repair(self):
        archive = read_validation(ROOT / "results/active-cell-detours.json.gz")
        self.assertEqual(evidence(), archive)
        self.assertEqual(verify(archive), 8)
        for route in archive["routes"]:
            self.assertEqual(max(m.bit_count() for _, _, m in route["neighbors"]), 14)
            self.assertEqual(min(m.bit_count() for _, _, m in route["trace"]),
                             0 if route["size"] == 5 else 14)
            self.assertEqual(route["intervention"]["blocked"], 8)
        for key in ("trace", "edits", "neighbors", "intervention"):
            damaged = deepcopy(archive)
            damaged["routes"][0][key] = []
            with self.assertRaises(EvidenceError):
                verify(damaged)
