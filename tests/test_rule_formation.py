from collections import Counter
import unittest

from local_self_modeling import rule_formation, rule_formation_reference
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.mutable_retention_reference import check_ranks
from local_self_modeling.native_wide_formation import advance
from local_self_modeling.native_wide_reference import stride
from local_self_modeling.validation import read_validation


def archived(name):
    return read_validation(ROOT / "results" / f"{name}.json.gz")


class RuleFormationTests(unittest.TestCase):
    def test_held_out_ambiguity(self):
        report = archived("rule-formation")
        winners = {w["word"]: w for w in report["winners"]}
        self.assertEqual(Counter(w["holdout"] for w in winners.values()), {4: 40, 2: 76})
        self.assertEqual(sum(winners[r["word"]]["holdout"] == 4 for r in report["runs"]), 96)
        self.assertTrue(all(not c["inverted"] for w in winners.values()
                            if w["holdout"] == 4 for c in w["cases"]))
        report["winners"][0]["cases"][0]["events"][0][2] ^= 1
        with self.assertRaisesRegex(EvidenceError, "events"):
            rule_formation_reference.verify(report)

    def test_probes_are_goal_blind(self):
        word = 150833
        for body in rule_formation.BODIES:
            rows = [rule_formation.trial(word, body, j, g, record=True)
                    for j in range(2) for g in range(2)]
            self.assertTrue(all(r["events"] == rows[0]["events"] and r["slots"] == rows[0]["slots"]
                                for r in rows))
            self.assertEqual([r["success"] for r in rows], [1] * 4)

    def test_teaching_sets(self):
        report = archived("rule-transfer")
        for key, tasks, count in (("unrestricted", 8, 116), ("coverage", 5, 44)):
            group = report[key]
            self.assertEqual((group["tasks"], group["bodies"]), (tasks, 4))
            self.assertEqual(group["counts"][4095], count)
            self.assertIsNotNone(group["counterexamples"][4095])
            self.assertEqual(group["counts"][65535], 40)

    def test_silent_absorption(self):
        report = archived("receipt-retention")
        self.assertEqual(len(report["deadline"]["stable"]), 40)
        self.assertEqual(sum(row["entry"] is None for row in report["deadline"]["runs"]), 4)
        self.assertTrue(all(r["final"] == 0 for r in report["explicit_only"]["runs"]))
        self.assertEqual(len(report["explicit_only"]["stable"]), 37176)

    def test_mutable_gate_outcomes_and_invalid_witness(self):
        report = archived("mutable-retention")
        self.assertEqual([row["gate"] for row in report["gates"] if row["reliable"]], [1])
        self.assertEqual(report["regions"]["imperfect"]["zero_path"], [0, 1 << 20])
        row = report["regions"]["reliable"]
        self.assertEqual(len(row["zero_path"]), 8)
        row["zero_path"][1] = 3
        from local_self_modeling.joint_emergence_reference import unpack
        with self.assertRaisesRegex(EvidenceError, "invalid gate"):
            check_ranks(row, unpack(report["status"], 1 << 21), {3})

    def test_native_exhaustion_and_restart(self):
        old, new, _, wide = archived("native-cyclic-scan")["runs"]
        for order in ("fifo", "lifo"):
            self.assertTrue(all(r["retained_score"] < 16 for r in old["orders"][order]))
            rows = new["orders"][order]
            self.assertEqual([rows[i]["retained_score"] for i in (30, 33, 43)], [16, 0, 16])
            self.assertEqual([r["clock"] for r in wide["orders"][order]], [262142, 262143, 0, 1])

    def test_native_rule_formation(self):
        witness, censored = archived("native-rule-formation")["runs"]
        self.assertEqual((witness["seed"], censored["seed"]), (9, 0))
        for rows in witness["orders"].values():
            self.assertEqual(len(rows), 44)
            self.assertTrue(all(r[3] == 150833 and r[2][1] and r[-1] == 54 for r in rows[12:]))

    def test_full_width_native_recovery(self):
        report = archived("native-wide-formation")
        self.assertEqual(sum(a is not None for a, _ in report["screen"]), 214)
        self.assertEqual([(i, pair) for i, pair in enumerate(report["screen"], 1) if pair[1]],
                         [(32818, [147, 232])])
        success, failure = report["runs"]
        for order in ("fifo", "lifo"):
            rows = success["orders"][order]
            self.assertEqual(len(rows), 384)
            self.assertEqual([rows[t]["retained_score"] for t in (147, 148, 149, 381, 382, 383)],
                             [16, 16, 0, 16, 16, 16])
            self.assertEqual({row["terminal_cells"] for row in rows}, {120})
            self.assertTrue(all(row["retained_score"] < 16 for row in failure["orders"][order]))

    def test_reused_template_and_retained_program(self):
        for run in archived("native-rule-reuse")["runs"]:
            for order in run["orders"].values():
                self.assertEqual((order["cells"], order["pairs"]), (2031, 585))
                self.assertEqual({row[-1] for row in order["rows"]}, {2085})
                if run["seed"] == 9:
                    self.assertEqual({row[3] for row in order["rows"][12:]}, {150833})

    def test_resource_stability_and_drift(self):
        report = archived("retention-budget")
        self.assertEqual([(sum(g["good"] for g in b["gates"]), sum(g["bad"] for g in b["gates"]))
                          for b in report["budgets"]], [(0, 0), (160, 0), (160, 166768)])
        self.assertEqual(sum(all(epoch["entry"] is not None for epoch in r["epochs"])
                             for r in report["runs"]), 1)

    def test_native_gate_changes_and_depletion(self):
        runs = archived("native-retention-budget")["runs"]
        for order in ("fifo", "lifo"):
            blank, silent, drift = [run["orders"][order]["rows"] for run in runs]
            self.assertEqual([i for i, row in enumerate(blank) if row[0] >= 18 and row[2][3]],
                             [10, 17, 20, 33])
            self.assertEqual([i for i, row in enumerate(silent) if row[2][2]], [15])
            self.assertEqual([i for i, row in enumerate(drift) if row[2][2]], [31])
            self.assertTrue(all(row[2][1] for row in drift[:16]))
            self.assertTrue(all(row[2][1] == 0 for row in drift[16:32]))
            self.assertEqual({row[-1] for row in blank + silent + drift}, {2718})

    def test_register_algebra(self):
        self.assertTrue(all(advance(seed) == stride(seed) for seed in range(65536)))
