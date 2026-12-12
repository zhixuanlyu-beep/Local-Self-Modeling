import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory

from local_self_modeling import active_cell_parity_reference, active_cell_parity_timing
from local_self_modeling.active_cell_organization_reference import scalar
from local_self_modeling.active_cell_persistence import compile_walk, search, sources
from local_self_modeling.active_cell_persistence_reference import audit_run
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


def read(study):
    return read_validation(ROOT / "results" / (study + ".json.gz"))


class ActivePersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = read("active-cell-persistence")["groups"]

    def test_budget_and_hits(self):
        for group, hits, steps in zip(self.groups, (35, 179), (25641, 4233)):
            self.assertEqual(len(group["runs"]), 256)
            winners = [row for row in group["runs"] if row["score"] == 16]
            self.assertEqual(len(winners), hits)
            self.assertEqual(min(row["steps"] for row in winners), steps)
            self.assertTrue(all(row["steps"] == 262144 and len(row["segments"]) == 64
                                for row in group["runs"] if row["score"] < 16))

    def test_prefix_and_corruption(self):
        seed = 35
        prefix = sources()[1]["runs"][seed]["history"]
        row = self.groups[1]["runs"][seed]
        with TemporaryDirectory() as folder:
            binary = compile_walk(folder, "active_walk.cpp")
            self.assertEqual(search((binary, 8, seed, prefix)), row)
            with self.assertRaisesRegex(EvidenceError, "prefix"):
                search((binary, 8, seed, ""))
            binary = compile_walk(folder, "active_walk_reference.cpp")
            self.assertEqual(audit_run((binary, 8, seed, prefix, row)), 16)
            for key in ("score", "segments", "history"):
                damaged = deepcopy(row)
                damaged[key] = None
                with self.assertRaises(EvidenceError):
                    audit_run((binary, 8, seed, prefix, damaged))
            missing = deepcopy(self.groups[1]["runs"][0])
            missing["segments"].pop()
            with self.assertRaisesRegex(EvidenceError, "segments"):
                audit_run((binary, 8, 0, sources()[1]["runs"][0]["history"], missing))

    def test_matched_history_and_transfer(self):
        organization = read("active-cell-organization")["groups"]
        for rows, group, redundant in zip(organization, self.groups, (0, 142)):
            self.assertEqual(sum(16 in r["deletion"] for r in rows), redundant)
            self.assertTrue(all(r["parity"] == [4, 4] for r in rows))
            self.assertTrue(all(min(m.bit_count() for m in r["separating"]) == 2 for r in rows))
            self.assertEqual(rows[0], scalar(group["runs"][rows[0]["seed"]]))
        self.assertTrue(all(r["codes"][2] for r in organization[0]))

    def test_rejected_conjecture_and_timing_exclusion(self):
        report = read("active-cell-parity")
        self.assertEqual(active_cell_parity_reference.verify(report), 450560)
        self.assertEqual(len(report["dual"]["exceptions"]), 64)
        self.assertEqual(report["organization"]["codes"][2], [])
        self.assertEqual(report["control"]["receipts"][0], 65535)
        report["dual"]["exceptions"].pop()
        with self.assertRaisesRegex(EvidenceError, "exceptions"):
            active_cell_parity_reference.verify(report)
        timing = read("active-cell-parity-timing")
        self.assertEqual(active_cell_parity_timing.verify(timing), 3200)
        self.assertEqual(timing["survivors"], [])
