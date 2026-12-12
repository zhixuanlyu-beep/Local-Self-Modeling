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

    def test_prefix_and_endogenous_latches(self):
        from local_self_modeling import active_cell_locks, active_cell_locks_reference
        archive = read_validation(ROOT / "results/active-cell-locks.json.gz")
        self.assertEqual(archive, active_cell_locks.evidence())
        self.assertEqual(active_cell_locks_reference.verify(archive), 825340)
        self.assertEqual([r["available"] for r in archive["selections"]], [65523, 65523])
        archive["prefix"][0]["from_blank"].pop()
        with self.assertRaises(EvidenceError):
            active_cell_locks_reference.verify(archive)

    def test_equal_score_escapes(self):
        from local_self_modeling import active_cell_exits, active_cell_exits_reference
        archive = read_validation(ROOT / "results/active-cell-exits.json.gz")
        self.assertEqual(archive, active_cell_exits.evidence())
        self.assertEqual(archive["prefix"]["size"], 648)
        self.assertEqual(len(archive["veto"]["edits"]), 6)
        self.assertEqual(active_cell_exits_reference.verify(archive), 2)
        archive["prefix"]["size"] -= 1
        with self.assertRaises(EvidenceError):
            active_cell_exits_reference.verify(archive)
