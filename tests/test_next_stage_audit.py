import unittest
from collections import Counter
from unittest.mock import patch

from local_self_modeling import boundary_minima, cell_ablation, recovery_confirmations, structural_recovery
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


def archive(name):
    return read_validation(ROOT / "results" / f"{name}.json.gz")


class AuditTests(unittest.TestCase):
    def test_deletions_and_delayed_deployment(self):
        report = cell_ablation.evidence()
        self.assertEqual(cell_ablation.verify(report), 504)
        for row in report["rows"]:
            self.assertEqual(row["deletions"].count(None), 8)
            self.assertEqual(row["deletions"].count(65535), 1)
        self.assertEqual([row["index"] for row in report["rows"]
                          if row["group"] == "general" and min(row["delays"]) == 65535], [2])
        report["rows"][0]["flips"][3] ^= 1
        with self.assertRaisesRegex(EvidenceError, "flips"):
            cell_ablation.verify(report)

    def test_probe_budget_and_impossibility(self):
        report = boundary_minima.evidence()
        self.assertEqual(boundary_minima.verify(report), 512)
        for family in report["families"].values():
            self.assertEqual(family["action"]["minimal"], [21, 69, 81, 84])
            self.assertEqual(family["action_and_accessible"]["probes"], 4)
            self.assertEqual(family["action_and_accessible"]["toggles"], 2)
            self.assertIsNone(family["observer"]["probes"])
        self.assertEqual(report["families"]["component_intervention"]["physical"]["probes"], 2)
        shared = report["families"]["shared_change"]["physical"]
        self.assertIsNone(shared["probes"])
        shared["aliases"][255] = None
        with self.assertRaisesRegex(EvidenceError, "aliases"):
            boundary_minima.verify(report)

    def test_policy_replay_rejects_invented_reactivation(self):
        report = archive("model-reuse")
        report["runs"][0]["traces"]["recall"][0]["reactivated"] = 0
        with patch.object(structural_recovery, "trajectory", side_effect=AssertionError):
            with self.assertRaisesRegex(EvidenceError, "reactivated"):
                structural_recovery.verify(report, "model-reuse")

    def test_no_publication_is_not_success(self):
        report = archive("recovery-confirmations")
        rows = [row for name in recovery_confirmations.SOURCES for run in report[name]["runs"]
                for trace in run.values() for row in trace]
        self.assertEqual(Counter(row["false_confirmation"] for row in rows), {False: 80, None: 12})
        self.assertEqual(sum(bool(row["incoming_errors"]) for row in rows), 72)
        self.assertEqual(sum(6 in (row["misleading_prefixes"] or []) for row in rows), 8)
        rows[0]["false_confirmation"] = True
        with self.assertRaisesRegex(EvidenceError, "false_confirmation"):
            recovery_confirmations.verify(report)
