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
