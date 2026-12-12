import unittest
from collections import Counter

from local_self_modeling import active_cell_bound, active_cell_five_reference
from local_self_modeling.active_cells import measure
from local_self_modeling.active_cells_reference import check_group
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.native_lifetime import schedules
from local_self_modeling.native_lifetime_reference import replay
from local_self_modeling.validation import read_validation
from random import Random


def archive(name):
    return read_validation(ROOT / "results" / f"{name}.json.gz")


class ActiveLifetimeTests(unittest.TestCase):
    def test_paired_population_and_witness_selection(self):
        screen = archive("native-lifetime")["screen"]
        self.assertEqual(Counter((a[0] is not None, b[0] is not None) for a, b in screen["paired"]),
                         {(False, False): 16315, (False, True): 33, (True, False): 34, (True, True): 2})
        self.assertEqual(list(schedules(screen)), [(2801, 30, 16808, 18), (0, 32, None, 0)])
        self.assertEqual(sum(e is not None for e, _ in screen["recovery"]), 443)

    def test_unchanged_stream_and_recovery(self):
        runs = archive("native-lifetime-paired")["runs"]
        self.assertEqual([r["seed"] for r in runs], [1294, 10092])
        for run, suffixes in zip(runs, ([202, 251], [38, 162])):
            for order in run["orders"].values():
                rng = Random(run["seed"])
                self.assertEqual(order["suffixes"], suffixes)
                self.assertEqual([row[0] for row in order["rows"]], [rng.randrange(21) for _ in range(512)])
                self.assertEqual({row[-1] for row in order["rows"]}, {2718})
                self.assertFalse(order["rows"][256][2][1])
                for stop, length in zip((256, 512), suffixes):
                    self.assertTrue(all(row[2][1:] == [1, 0, 0] for row in order["rows"][stop-length:stop]))

    def test_reject_reset_or_fabricated_delivery(self):
        row = archive("native-lifetime")["runs"][0]["orders"]["fifo"]["rows"][0]
        for index in (2, 3):
            from copy import deepcopy
            forged = deepcopy(row)
            if index == 2:
                forged[2][1] ^= 1
            else:
                forged[3] = 0
            with self.assertRaises(EvidenceError):
                replay([bytes([2]*16)], 0, Random(2801), 0, 0, 1, [forged])

    def test_bound_and_frozen_inversion(self):
        small = archive("active-cell-bound")
        self.assertEqual(active_cell_bound.verify(small), 100663296)
        self.assertEqual(small["perfect"], 0)
        five = archive("active-cell-five")
        self.assertEqual(active_cell_five_reference.verify(five), 51840000)
        self.assertEqual(five["perfect"], 2428)
        witness = five["first"]
        self.assertEqual(measure(witness["cells"], witness["outputs"]), 16)
        self.assertEqual(witness["analysis"]["blocked"], 8)
        witness["analysis"]["receipts"][2] ^= 1
        with self.assertRaisesRegex(EvidenceError, "receipts"):
            active_cell_five_reference.verify(five)

    def test_stalls_and_failure_integrity(self):
        records = archive("active-cell-neighbors")["groups"]
        self.assertEqual(sum(group["stalled"] for group in records), 754)
        self.assertTrue(all(group["ties"] == 256 and not group["perfect"] for group in records))
        group = archive("active-cells")["groups"][0]
        group["runs"][0]["history"] = ""
        with self.assertRaisesRegex(EvidenceError, "truncated"):
            check_group((3, group))
