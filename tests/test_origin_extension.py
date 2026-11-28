from copy import deepcopy
from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.interface_checks import census, check_witness, reference_census, witness
from local_self_modeling.origin_extension import declared, replicates


ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "origin.json.gz"


class OriginExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.origin, cls.plan, _ = declared(ARCHIVE)

    def test_one_premise_at_a_time_and_independent_counts(self):
        expected = [(2, 2, 2), (4, 2, 2), (4, 2, 2), (3000, 3000, 1872)]
        for interface, values in zip(self.plan["interfaces"], expected):
            with self.subTest(interface=interface["name"]):
                actual = census(interface)
                self.assertEqual(actual, reference_census(interface))
                self.assertEqual(tuple(actual[key] for key in (
                    "perfect_pairs", "joint_effect_pairs", "predictive_coordinate_pairs",
                )), values)
                check_witness(interface, witness(interface))

    def test_coordinate_interventions_do_not_imply_coordinate_prediction(self):
        interface = self.plan["interfaces"][-1]
        example = witness(interface)
        for row in example["rows"]:
            bits = (row["message"] & 1, row["message"] >> 1)
            self.assertEqual(bits[0] ^ bits[1], row["effect"])
            self.assertTrue(all(change["outcome"] != row["outcome"] for change in row["overrides"]))
        example["rows"][0]["overrides"][1]["outcome"] ^= 1
        with self.assertRaisesRegex(EvidenceError, "overrides"):
            check_witness(interface, example)

    def test_disjoint_seeds_replay_and_reject_changes_in_checkpoint(self):
        settings = dict(self.origin["selection"], evaluations_per_seed=32)
        block = dict(self.plan["replication"], seed_count=1)
        self.assertGreaterEqual(block["first_seed"], settings["seeds"])
        rows = replicates(settings, block)
        self.assertEqual(replicates(settings, block, expected=rows), rows)
        bad = deepcopy(rows)
        bad[0]["transcript"]["checkpoints"][0]["sha256"] = "!"
        with self.assertRaisesRegex(EvidenceError, "replication reward/48.*sha256"):
            replicates(settings, block, expected=bad)
        with self.assertRaisesRegex(EvidenceError, "replication matrix"):
            replicates(settings, block, expected=rows[:-1])
