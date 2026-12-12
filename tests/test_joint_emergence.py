import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from local_self_modeling import formation_barriers
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.framework import BodyEpisode, CONTEXTS
from local_self_modeling.joint_emergence import EDITS, SIZE, evaluate, pack
from local_self_modeling.joint_emergence_reference import edits, unpack, verify
from local_self_modeling.validation import read_validation

ROOT = Path(__file__).resolve().parents[1]


class JointEmergenceTests(unittest.TestCase):
    def archive(self):
        return read_validation(ROOT / "results" / "joint-emergence.json.gz")

    def test_only_one_command_after_commit(self):
        events = []

        class Timeline(BodyEpisode):
            def commit(self, wiring, memory):
                events.append("commit")
                return super().commit(wiring, memory)

            def reveal(self, signal):
                events.append("goal")
                return super().reveal(signal)

            def act(self, route):
                events.append("action")
                return super().act(route)

        self.assertEqual(evaluate("standard", 0, episode_factory=Timeline), 8)
        self.assertEqual(events, ["commit", "goal", "action"] * len(CONTEXTS))

        class ReadEarly(BodyEpisode):
            def pulse(self, socket):
                self.reveal(None)

        with self.assertRaisesRegex(ValueError, "after model commit"):
            evaluate("standard", 0, episode_factory=ReadEarly)

    def test_neighborhood_and_region_controls(self):
        report = self.archive()
        for site in (0, 1, 253321, SIZE - 1):
            self.assertEqual(len(set(edits(site))), 21)
            self.assertEqual(set(edits(site)), {site ^ mask for mask in EDITS})
        standard = report["profiles"]["standard"]["rules"]
        self.assertEqual(standard["strict"]["counts"], [26336, 13788, 13788])
        self.assertEqual(standard["neutral"]["zero_failure"], [0, 1, 0])
        self.assertEqual(report["profiles"]["blocked"]["histogram"], {"8": SIZE})

    def test_reject_forged_score(self):
        report = self.archive()
        profile = report["profiles"]["standard"]
        scores = bytearray(unpack(profile["scores"], SIZE))
        scores[0] += 1
        profile["scores"] = pack(scores)
        with self.assertRaisesRegex(EvidenceError, "score census"):
            verify(report)

    def test_reject_deleted_failure_witness(self):
        report = self.archive()
        report["profiles"]["standard"]["rules"]["strict"]["zero_failure"] = None
        with self.assertRaisesRegex(EvidenceError, "missing zero-start witness"):
            verify(report)

    def test_reject_forged_structure_and_premature_goal(self):
        report = self.archive()
        winner = report["profiles"]["standard"]["winners"][0]
        winner["structure"] ^= 1
        with self.assertRaisesRegex(EvidenceError, "winning structure"):
            verify(report)
        winner["structure"] ^= 1
        winner["cases"][0]["goal_before_commit"] = 0
        with self.assertRaisesRegex(EvidenceError, "intervention trace"):
            verify(report)

    def test_step_loss_and_historical_drawdown_can_differ(self):
        scores = bytes([13, 12, 7, 5, 9, 7, 12, 6, 8, 10, 14, 9, 5, 12, 10, 16])
        with patch.object(formation_barriers, "EDITS", (1, 2, 4, 8)):
            baseline = formation_barriers.step_threshold(scores, [15], 0)
            step, _ = formation_barriers.costs(scores, [15], formation_barriers.step_threshold, baseline)
            drawdown, _ = formation_barriers.costs(scores, [15], formation_barriers.peak_threshold, baseline)
        self.assertEqual((step[0], drawdown[0]), (2, 3))

    def test_blocked_costs_are_infinite(self):
        report = read_validation(ROOT / "results" / "formation-barriers.json.gz")
        for measure in ("single_step", "drawdown"):
            self.assertEqual(report["profiles"]["blocked"][measure]["counts"], {"255": SIZE})
            self.assertEqual(report["profiles"]["standard"][measure]["counts"], {"0": SIZE})


class NextStageControlsTests(unittest.TestCase):
    def read(self, study):
        return read_validation(ROOT / "results" / f"{study}.json.gz")

    def test_failure_preserved_under_declared_cell_budget(self):
        cells = self.read("undifferentiated-cells")
        for profile in cells["exact"].values():
            self.assertEqual(profile["winners"], [])
        for group in cells["sampled"].values():
            self.assertEqual(Counter(len(run["history"]) for run in group["runs"]), {10924: 256})
            self.assertEqual(group["winners"], [])
        timed, zero, *_ = self.read("undifferentiated-cells-timing")["cases"]
        self.assertEqual((timed["score"], zero["score"], timed["flip_scores"][3]), (16, 8, 0))

    def test_native_reopens_and_repairs(self):
        archive = self.read("native-local-search")
        prewired = archive["prewired"]["orders"]
        self.assertEqual(prewired["fifo"]["rows"], prewired["lifo"]["rows"])
        self.assertEqual(prewired["fifo"]["terminal_cells"], 69)
        self.assertEqual([row["retained_score"] for row in prewired["fifo"]["rows"]], [12, 16, 16])
        trace = next(row for row in archive["runs"] if row["name"] == "frozen-deploy-reopen-repair")
        for rows in trace["orders"].values():
            self.assertEqual([r["retained_score"] for r in rows], [16, 16, 0, 4, 8, 12, 16, 16])
            self.assertEqual([r["accepted"] for r in rows], [0, 0, 0, 1, 1, 1, 1, 0])
            self.assertEqual({r["terminal_cells"] for r in rows}, {69})


    def test_timed_cells_from_blank_and_frozen_interventions(self):
        report = self.read("undifferentiated-cells-formation")
        self.assertEqual([r["seed"] for r in report["general"]["runs"] if r["score"] == 16],
                         [92, 140, 221, 239])
        winners = report["general"]["winners"]
        self.assertEqual(len(winners), 4)
        self.assertTrue(any([0, 1] in row["minimal_roles"]["memory"] for row in winners))
        for row in winners:
            self.assertEqual((row["forced_command_prediction"], row["late_actuator_swap"], row["late_parity"]),
                             ([16, 16], 8, 8))
            self.assertEqual(row["history_exchange_score"], 0)

    def test_internal_native_search_and_prewired_withdrawal(self):
        report = self.read("native-autonomous-choice")
        self.assertEqual(report["coverage"]["positions"], SIZE)
        blocked = report["runs"][1]["orders"]["fifo"]
        self.assertEqual([row["clock"] for row in blocked], list(range(16)))
        self.assertEqual({row["retained_score"] for row in blocked}, {8})
        for order in report["prewired"]["orders"].values():
            self.assertEqual([row["retained_score"] for row in order["rows"]], [12, 16, 16, 0])
            self.assertEqual(order["terminal_cells"], 84)

    def test_model_reuse_partial_validation_has_false_confirmations(self):
        report = self.read("structural-traps")
        self.assertEqual(report["summary"]["existence_change"],
                         {"neutral": {"0": 32}, "strict": {"0": 8, "1": 24}})
        self.assertEqual(report["summary"]["false_success_prefixes"]["6"], 4)


    def test_native_modules_are_reclaimed_and_reusable(self):
        router = self.read("native-reusable-router")["runs"][-1]
        for rows in router["orders"].values():
            self.assertEqual(len(rows), 256)
            self.assertEqual({row[-1] for row in rows}, {15})
        controller = self.read("native-reusable-controller")
        for order in controller["orders"].values():
            self.assertEqual([row["retained_score"] for row in order["rows"]], [12, 16, 16, 0, 4])
            self.assertEqual({row["terminal_cells"] for row in order["rows"]}, {order["code_cells"] + 84})
        full = controller["closure"]["runs"][1]
        self.assertEqual(full["control"]["width"], 18)
        self.assertEqual([row["structure"] for row in full["orders"]["fifo"]["rows"]], [0, 1, 3, 2, 6, 7, 5, 4])
