from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.noisy_diagnosis import diagnose_noisy
from local_self_modeling.record_graph import RecordGraph
from local_self_modeling.validation import (
    canonical_json, graph_subset, load_plan, read_json, read_validation, verify_validation,
)
from local_self_modeling.validation_matrix import DONORS, Trial, evaluate, fault_positions, trials
from local_self_modeling.validation_reference import (
    audit_adaptive, audit_trial, check_graph_subset, direct_word, memory_budget, robust_control,
)


class ValidationTests(unittest.TestCase):
    def test_preregistered_case_count_and_unique_cases(self):
        plan, _ = load_plan()
        all_trials = list(trials(plan))
        primary = [trial for trial in all_trials if trial.kind in ("transition", "topology")
                   and trial.schedule == "fifo" and trial.control == "intact"]
        self.assertEqual(len(primary), 22720)
        self.assertEqual(len(set(primary)), 22720)
        self.assertEqual(len(set(all_trials)), len(all_trials))

    def test_fixed_observations_separate_exactly_at_threshold(self):
        for distance, flips, erasures in product(range(1, 5), (0, 1), (0, 1)):
            outputs = []
            for value in (0, 1):
                outputs.append({
                    tuple(None if i == erase else value ^ (i == flip) for i in range(distance))
                    for flip, erase in fault_positions(distance, flips, erasures)
                })
            with self.subTest(distance=distance, flips=flips, erasures=erasures):
                self.assertEqual(outputs[0].isdisjoint(outputs[1]), distance > 2 * flips + erasures)

    def test_all_schedule_subset_and_no_early_read(self):
        plan, _ = load_plan()
        for entry in read_json(canonical_json(graph_subset(plan))):
            check_graph_subset(entry)
        graph = RecordGraph([(0, 1)])
        with self.assertRaisesRegex(ValueError, "read before readiness"):
            graph.frozen()
        with self.assertRaisesRegex(ValueError, "acknowledgments"):
            graph.step(-1)
        graph.step(0)
        graph.step(-1)
        self.assertEqual(graph.frozen(), ((0, 0, 1, 0),))

    def test_rejects_mutated_observation_trajectory(self):
        trial = Trial("transition", DONORS[0], 0)
        entry = evaluate(trial)
        audit_trial(entry, trial.identity())
        for trace in (entry["trace"][:-1], entry["trace"][:1] + entry["trace"],
                      [1, *entry["trace"][1:]]):
            with self.subTest(trace=trace):
                broken = deepcopy(entry)
                broken["trace"] = trace
                with self.assertRaises(EvidenceError):
                    audit_trial(broken, trial.identity())
        broken = deepcopy(entry)
        broken["predictions"] = "x" + broken["predictions"][1:]
        with self.assertRaises(EvidenceError):
            audit_trial(broken, trial.identity())

    def test_prediction_and_control_distinguish_model_intervention(self):
        for world, initial in product(DONORS, (0, 1)):
            intact = evaluate(Trial("transition", world, initial))
            swapped = evaluate(Trial("transition", world, initial, control="swapped_model"))
            self.assertEqual(intact["records"], swapped["records"])
            self.assertEqual(intact["predictions"], swapped["predictions"])
            self.assertTrue(intact["control"][2])
            self.assertFalse(swapped["control"][2])
        self.assertTrue(robust_control(DONORS, 0))
        self.assertFalse(any(all(direct_word(table, 0, word) == 1 for table in DONORS)
                             for word in product((0, 1), repeat=2)))

    def test_adaptive_threshold_and_independent_policy_validation(self):
        for opportunities, flips, erasures, depth in ((2, 1, 0, None), (3, 1, 0, 6), (4, 1, 1, 8)):
            entry = read_json(canonical_json(diagnose_noisy(opportunities, flips, erasures)))
            self.assertEqual(entry["depth"], depth)
            audit_adaptive(entry)
            if depth is not None:
                invalid = deepcopy(entry)
                invalid["policy"][1].pop()
                with self.assertRaises(EvidenceError):
                    audit_adaptive(invalid)

    def test_memory_minimum_for_online_prefixes(self):
        table = memory_budget()
        self.assertEqual([row["solutions"] for row in table], [0, 0, 6])
        self.assertEqual(table[2]["first"], (0, 1, 2))

    def test_archive_rejects_missing_and_repeated_cases(self):
        archive = Path(__file__).resolve().parents[1] / "results" / "validation.json.gz"
        report = read_validation(archive)
        original = report["trials"]
        report["trials"] = original[:-1]
        with self.assertRaisesRegex(EvidenceError, "missing or extra trial"):
            verify_validation(report, None)
        report["trials"] = [original[0], *original[:-1]]
        with self.assertRaisesRegex(EvidenceError, "trial identity"):
            verify_validation(report, None)
