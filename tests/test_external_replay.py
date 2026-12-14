from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.external_float import fused_dot
from local_self_modeling.external_replay import check_profile_replay
from local_self_modeling.validation import canonical_json, read_json


RESULTS = Path(__file__).resolve().parents[1] / "results"


def digest(value):
    return sha256(canonical_json(value) + b"\n").hexdigest()


class ReplayProfileTests(unittest.TestCase):
    def test_small_dot_keeps_the_fused_residual_and_rejects_unequal_lengths(self):
        epsilon = 2.0**-27
        self.assertEqual(fused_dot([-1.0, 1 + epsilon, 0, 0], [1.0, 1 - epsilon, 0, 0]), -epsilon**2)
        with self.assertRaises(ValueError):
            fused_dot([1.0, 2.0], [1.0])

    def test_equal_signed_zeros_still_need_the_exact_digest(self):
        original = {"weights": [0.0]}
        raw = canonical_json(original) + b"\n"
        changed = {"weights": [-0.0]}
        with self.assertRaisesRegex(EvidenceError, "exact replay SHA-256"):
            check_profile_replay(changed, raw, "fit", digest(original), digest(changed), {"weights[]": 1e-13})

    def test_audited_optimizers_are_complete_profiles_not_mix_and_match(self):
        raw = (RESULTS / "paired-readout-deterministic-composite-calibration.json").read_bytes()
        settings = (
            raw, "deterministic composite optimization",
            "da8ac256e5a1459fab549a85b0e7f5c61ca8a72c4de4ea88b751fb8db6ec1768",
            (
                "f40104d35d62c7e979ec4c8204b3d90dbf42bdf38ebe4a445c443c17a3098f04",
                "d5cd480b71ae4647f544db6794314542bba28bd5609bdd28aa7fbfc974ded67e",
            ),
            {"cartpole.joint.multipliers[]": 3.6e-11},
        )
        fresh = read_json(raw)
        check_profile_replay(fresh, *settings)
        multipliers = fresh["cartpole"]["joint"]["multipliers"]
        for pair in ((0.7555687956842, 0.260554686051), (0.7555687956758, 0.2605546860909)):
            multipliers[1:3] = pair
            with redirect_stdout(StringIO()) as log:
                check_profile_replay(fresh, *settings)
            self.assertIn("changed rounded floats=2", log.getvalue())
        multipliers[1] = 0.7555687956842
        with self.assertRaisesRegex(EvidenceError, "alternate replay SHA-256"):
            check_profile_replay(fresh, *settings)

    def test_exact_and_recorded_haswell_prefix_profiles(self):
        cases = [
            ("external-shared-disturbance-preassigned", "cartpole", "64", 6,
             "20b1bd09aeb6419687884835a3e4a6e627740e652d09d1258ed5d3fa43d0dd50",
             "eaa1351a4caf8464d7572631abbe4c10a74e0d4ae6b969bb972a16069955f894"),
            ("external-action-clock-certification-calibration", "four_tank", "48", 0,
             "e66da26f39d93b685425d76c513b34aa631b9f94da6fa0fb1c05c0d5fb31ac0a",
             "ff0121e70ebeaa650ebffd9cb6f4f8876590ea4902c9d0036aa73bba4fa5e515"),
        ]
        for stem, plant, horizon, slot, archived, alternate in cases:
            with self.subTest(study=stem):
                raw = (RESULTS / f"{stem}.json").read_bytes()
                fresh = read_json(raw)
                grid = fresh["plants"][plant]["horizons"][horizon]["dual_grid"][slot]
                base = f"plants.{plant}.horizons.{horizon}.dual_grid[]."
                if plant == "cartpole":
                    grid["weighted_prefix_rewards"]["64"][14] = 0.3819657644271
                    field = "weighted_prefix_rewards.64[]"
                else:
                    grid["prefix_rewards"]["48"][0][17] = 0.3524265001512
                    field = "prefix_rewards.48[][]"
                settings = (raw, stem, archived, alternate, {base + field: 1.01e-13})
                before = deepcopy(fresh)
                with redirect_stdout(StringIO()) as log:
                    check_profile_replay(read_json(raw), *settings)
                    self.assertFalse(log.getvalue())
                    check_profile_replay(fresh, *settings)
                self.assertIn("changed rounded floats=1", log.getvalue())
                self.assertEqual(before, fresh)
                with self.assertRaisesRegex(EvidenceError, "archive SHA-256"):
                    check_profile_replay(fresh, raw + b" ", *settings[1:])

    def test_action_clock_holdout_needs_the_complete_profile(self):
        raw = (RESULTS / "external-action-clock-certification.json").read_bytes()
        fresh = read_json(raw)
        changes = [
            ("cartpole", "24", 5, "23", 0, 13, 0.2649526397795),
            ("cartpole", "48", 1, "48", 1, 6, 0.4416542774651),
            ("cartpole", "48", 6, "48", 0, 23, 0.2623911129854),
            ("four_tank", "48", 0, "47", 1, 46, 0.5646462586676),
            ("four_tank", "48", 0, "48", 0, 43, 0.1620884752718),
        ]
        limits = {}
        for plant, horizon, slot, prefix, action, index, value in changes:
            grid = fresh["plants"][plant]["horizons"][horizon]["dual_grid"][slot]
            grid["prefix_rewards"][prefix][action][index] = value
            limits[f"plants.{plant}.horizons.{horizon}.dual_grid[].prefix_rewards.{prefix}[][]"] = 1.01e-13
        settings = (
            raw, "action-clock holdout",
            "47a0807b689a8002d32fab713b280160995e5127a1cc870a36d8c1aeb94624d3",
            "a42a275294d4b20cd20e0d7d8264bcf3be5654259cc15237d03a17838a537adc",
            limits,
        )
        with redirect_stdout(StringIO()) as log:
            check_profile_replay(fresh, *settings)
        self.assertIn("changed rounded floats=5", log.getvalue())
        fresh["plants"]["four_tank"]["horizons"]["48"]["dual_grid"][0]["prefix_rewards"]["48"][0][43] = 0.1620884752717
        with self.assertRaisesRegex(EvidenceError, "alternate replay SHA-256"):
            check_profile_replay(fresh, *settings)

    def test_only_the_complete_registered_alternate_replay_is_permitted(self):
        frozen = {"rewards": [0.1, 0.2], "accepted": True, "count": 1, "bound": 0.25}
        raw = canonical_json(frozen) + b"\n"
        registered = {**frozen, "rewards": [0.1000000000001, 0.2]}
        swapped = {**frozen, "rewards": [0.1, 0.2000000000001]}
        with self.assertRaisesRegex(EvidenceError, "alternate replay SHA-256"):
            check_profile_replay(swapped, raw, "test", digest(frozen), digest(registered), {"rewards[]": 1.01e-13})

        # Even a new digest cannot relax structure, types, gates, bounds or the error budget.
        for change in ({"accepted": 1}, {"accepted": False}, {"count": True}, {"count": 2},
                       {"bound": 0.2500000000001}, {"rewards": [0.1000000000002, 0.2]},
                       {"rewards": (0.1, 0.2)}, {"rewards": [0.1]}, {"extra": 1}):
            with self.subTest(change=change), self.assertRaises(EvidenceError):
                fresh = {**frozen, **change}
                check_profile_replay(fresh, raw, "test", digest(frozen), digest(fresh), {"rewards[]": 1.01e-13})
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(EvidenceError):
                fresh = {**frozen, "rewards": [0.1, value]}
                check_profile_replay(fresh, raw, "test", digest(frozen), digest(registered), {"rewards[]": 1.01e-13})
