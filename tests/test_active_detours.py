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

    def test_directed_exits_and_reset(self):
        from local_self_modeling import active_cell_overwrite, active_cell_overwrite_reference
        from local_self_modeling import active_cell_reset, active_cell_reset_reference
        exits = read_validation(ROOT / "results/active-cell-overwrite.json.gz")
        self.assertEqual(exits, active_cell_overwrite.evidence())
        self.assertEqual(active_cell_overwrite_reference.verify(exits), 98)
        self.assertEqual(sum(len(x["edits"]) == 1 for x in exits["searches"]), 88)
        self.assertTrue(all(x["outcome"] == "retreat" for x in exits["searches"]))
        resets = read_validation(ROOT / "results/active-cell-reset.json.gz")
        self.assertEqual(resets, active_cell_reset.evidence())
        self.assertEqual(active_cell_reset_reference.verify(resets), 98)
        for row in resets["routes"]:
            self.assertEqual(row["outcome"], "reset")
            self.assertLess(row["silent"], row["reset"])
            self.assertEqual(row["confirmation"]-row["reset"], 23)
        for report, field, verifier in ((resets, "routes", active_cell_reset_reference),
                                        (exits, "searches", active_cell_overwrite_reference)):
            damaged = deepcopy(report)
            damaged[field].pop()
            with self.assertRaises(EvidenceError):
                verifier.verify(damaged)
        resets["routes"][0]["edits"][-1] = 116
        with self.assertRaises(EvidenceError):
            active_cell_reset_reference.verify(resets)

    def test_socket_replica(self):
        from local_self_modeling import active_cell_shadow, active_cell_shadow_reference
        archive = read_validation(ROOT / "results/active-cell-shadow.json.gz")
        self.assertEqual(archive, active_cell_shadow.evidence())
        self.assertEqual(active_cell_shadow_reference.verify(archive), 512)
        self.assertEqual(len(archive["signatures"]), 48)
        for r in archive["witnesses"]:
            self.assertLess(r["switch"], r["blank"])
            self.assertEqual(len(r["edits"])-r["blank"], 23)
            self.assertLessEqual(len(r["edits"]), 6*r["size"]+38)
        for key in ("switch", "blank", "sha256"):
            damaged = deepcopy(archive)
            damaged["witnesses"][0][key] = None
            with self.assertRaises(EvidenceError):
                active_cell_shadow_reference.verify(damaged)
