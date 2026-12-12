from pathlib import Path
from random import Random
import unittest

from local_self_modeling import free_cells, late_capacity, native_cycle
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.framework import BodyEpisode, CONTEXTS
from local_self_modeling.local_emergence import calibrate, edits, enabled, ranks, walk
from local_self_modeling.local_emergence_reference import check_rule, verify
from local_self_modeling.validation import read_validation


def archive(name):
    return read_validation(Path(__file__).resolve().parents[1] / f"results/{name}.json.gz")


class LocalEmergenceTests(unittest.TestCase):
    def test_complete_calibration(self):
        for i, score in ((0, 8), (1563, 16)):
            episodes = [BodyEpisode("standard", c) for c in CONTEXTS]
            self.assertEqual(calibrate(i, episodes)[0], score)
            self.assertTrue(all(e.issued == {0, 1} for e in episodes))
            self.assertEqual(len(set(edits(i))), 17)

    def test_walk_and_branch_witnesses(self):
        self.assertEqual(walk("standard", 0, "strict", Random(0), 4), [0])
        self.assertEqual(walk("standard", 1563, "random", Random(0), 4), [1563])
        scores = archive("local-emergence")["profiles"]["standard"]["scores"]
        for path in ([7, 263, 3335, 3367], [7, 1031]):
            for i, j in zip(path, path[1:]):
                self.assertIn(j, enabled(i, scores.__getitem__, "strict"))
            self.assertFalse(list(enabled(path[-1], scores.__getitem__, "strict")))
        self.assertEqual(scores[1031], 12)
        self.assertEqual(scores[3367], 16)

    def test_quantifiers(self):
        graph = [[1, 2], [0], [], [2, 4], []]
        self.assertEqual(ranks(graph, [2]), [1, 2, 0, 1, -1])
        self.assertEqual(ranks(graph, [2], True), [-1, -1, 0, -1, -1])
        self.assertEqual(ranks(graph, [4]), [-1, -1, -1, 1, 0])

    def test_archive_and_forged_rank(self):
        report = archive("local-emergence")
        self.assertEqual(verify(report), 49152)
        data = report["profiles"]["standard"]
        rules = data["rules"]
        self.assertEqual(rules["neutral"]["counts"], [16384, 60, 16384])
        rules["neutral"]["worst"][0] = 1
        with self.assertRaises(EvidenceError):
            check_rule(rules["neutral"], data["scores"], "neutral")

    def test_exchangeable_cells(self):
        report = archive("free-cells")
        self.assertEqual(free_cells.verify(report), 128)
        run = report["runs"][32]["audit"]
        self.assertEqual(run["minimal_masks"], [[3], [1]])
        self.assertEqual(run["parity"], 4)
        run["successes"][1] = 16
        with self.assertRaises(EvidenceError):
            free_cells.check_interventions(report["runs"][32])

    def test_capacity_and_counterexample(self):
        report = archive("late-capacity")
        self.assertEqual(late_capacity.verify(report), 5)
        case = report["cases"][-1]
        self.assertEqual(sum(case["all"]), 4140)
        self.assertEqual(case["perfect"], [0] * 8 + [1])
        case["conflicts"]["7"][-1] = 3
        with self.assertRaises(ValueError):
            late_capacity.verify(report)

    def test_native_trace_has_a_blind_interval(self):
        runs = archive("native-cycle")["runs"]
        for run in runs:
            for order in ("first", "last"):
                self.assertEqual(run[order]["rows"], list(native_cycle.reference(run["events"])))
        normal, inverted = (run["first"]["rows"] for run in runs[:2])
        self.assertEqual(normal[0], inverted[0])
        self.assertNotEqual(normal[1][2], inverted[1][2])
        self.assertEqual(normal[2][-1], 0)
        self.assertEqual(normal[3], [4, 0, 0, 0, 0])
        self.assertEqual(normal[4][-1], 2)
