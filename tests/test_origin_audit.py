from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.origin_audit import (
    build_origin_trace, check_source_claims, controls, inputs, normalize, verify_origin_trace,
)
from local_self_modeling.origin_replay import physical_reward
from local_self_modeling.origin_reference import rollout


ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "origin.json.gz"


class OriginAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = normalize(build_origin_trace(ARCHIVE, "reward", 4))
        cls.source, cls.plan, _ = inputs(ARCHIVE)

    def test_full_trace_replays_every_evaluation_and_has_population_checkpoints(self):
        with patch("local_self_modeling.origin.evolution", side_effect=AssertionError), \
                patch("local_self_modeling.origin.reward", side_effect=AssertionError), \
                patch("local_self_modeling.origin.mutate", side_effect=AssertionError):
            self.assertEqual(verify_origin_trace(self.trace, ARCHIVE), 4096)
        self.assertEqual([row["evaluation"] for row in self.trace["transcript"]["checkpoints"]],
                         list(range(256, 4097, 256)))
        births = self.trace["transcript"]["checkpoints"][-1]["population_births"]
        self.assertTrue(all(0 <= birth <= 4096 for birth in births))
        self.assertEqual(len(births), 12)

    def test_trace_rejects_gaps_duplicates_and_changed_data(self):
        incomplete = dict(self.trace, events=self.trace["events"][1:])
        with self.assertRaisesRegex(EvidenceError, "incomplete or extra"):
            verify_origin_trace(incomplete, ARCHIVE)
        repeated = dict(self.trace, events=[self.trace["events"][0], *self.trace["events"][:-1]])
        with self.assertRaisesRegex(EvidenceError, "reward/4 evaluation 2"):
            verify_origin_trace(repeated, ARCHIVE)
        for field, value in (("physical_reward", 99), ("rank", [99, 0]), ("parent_birth", 999)):
            first = dict(self.trace["events"][0], **{field: value})
            corrupt = dict(self.trace, events=[first, *self.trace["events"][1:]])
            with self.subTest(field=field):
                with self.assertRaisesRegex(EvidenceError, rf"evaluation 1\.{field}"):
                    verify_origin_trace(corrupt, ARCHIVE)

    def test_causal_controls_separate_prediction_influence_and_current_input(self):
        panel = controls(self.source)
        real = panel["causal_predictor"]["gates"][0]
        self.assertEqual((real["effect_polarity"], real["action_changes"], real["causal_predictor"]),
                         (0, 16, True))
        unused = panel["unused_predictor"]["gates"][0]
        self.assertEqual((unused["effect_polarity"], unused["action_changes"], unused["causal_predictor"]),
                         (0, 0, False))
        shortcut = panel["goal_dependent_signal"]["gates"][0]
        self.assertEqual((shortcut["effect_polarity"], shortcut["action_changes"], shortcut["causal_predictor"]),
                         (None, 16, False))
        self.assertEqual(panel["stale_sensor"]["physical_reward"], 8)
        self.assertTrue(all(row["pulses"] == [1, 0] for row in panel["stale_sensor"]["cases"]))

    def test_reference_reward_agrees_with_scalar_executions_for_trace_genomes(self):
        for event in self.trace["events"][::19]:
            registers, gates = event["genome"]
            genome = tuple(registers), tuple((tuple(wires), mask) for wires, mask in gates)
            for observe in (False, True):
                self.assertEqual(physical_reward(genome, observe), rollout(genome, observe)[0])

    def test_rejects_forged_binding_checkpoints_and_published_totals(self):
        forged = dict(self.trace, source=dict(self.trace["source"], archive_sha256="0" * 64))
        with self.assertRaisesRegex(EvidenceError, "origin source binding"):
            verify_origin_trace(forged, ARCHIVE)
        forged = dict(self.trace, transcript=deepcopy(self.trace["transcript"]))
        forged["transcript"]["checkpoints"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(EvidenceError, "checkpoints.*sha256"):
            verify_origin_trace(forged, ARCHIVE)
        manual = dict(self.source, summary=deepcopy(self.source["summary"]))
        manual["summary"]["reward"]["predictor_reached"] += 1
        with self.assertRaisesRegex(EvidenceError, "published frequency summary"):
            check_source_claims(manual, self.plan)
