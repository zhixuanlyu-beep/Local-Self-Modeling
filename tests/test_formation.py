from copy import deepcopy
from itertools import combinations
import unittest

from local_self_modeling.diagnosis import Experiment, adaptive_policy, diagnose
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.formation import (
    generate_formation_report,
    hidden_twins,
    irreversible_probes,
    verify_formation_report,
)


class FormationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = generate_formation_report()

    def test_exhaustive_census_and_memory_lower_bound(self):
        census = self.report["memory"]["census"]
        self.assertEqual([row["states"] for row in census], [1, 2, 3, 4])
        self.assertEqual([row["tables"] for row in census], [1, 16, 729, 65536])
        # For the four-state case, count the possible (U(0,0), U(0,1)) pairs.
        # Equal successors fail. If one successor is 0 there are 6 pairs,
        # each allowing 2 orders of the two remaining states, with 4^4 free entries.
        # Otherwise there are also 6 pairs, with 4! distinct outputs and 4^2 free entries.
        four_state_solutions = 6 * 2 * 4**4 + 6 * 24 * 4**2
        self.assertEqual([row["predictive_tables"] for row in census], [0, 0, 0, four_state_solutions])

    def test_formed_states_support_prediction_and_causal_control(self):
        memory = self.report["memory"]
        self.assertEqual(len(set(memory["terminal_states"])), 4)
        self.assertEqual(len(memory["intact"]), 8)
        self.assertEqual(len(memory["swapped"]), 8)
        held_out = 0
        for intact, swapped in zip(memory["intact"], memory["swapped"]):
            law = intact["law"]
            self.assertEqual(swapped["law"], law)
            self.assertEqual(intact["initial_state"], swapped["initial_state"])
            self.assertEqual(intact["training"], swapped["training"])
            self.assertEqual(intact["before"], swapped["before"])
            self.assertEqual([event["signal"] for event in intact["training"]], law)
            self.assertEqual(len(intact["held_out"]), 2)
            for row in intact["held_out"]:
                state = row["state"]
                expected = 1 - state if law[row["action"]] else state
                self.assertEqual(row["prediction"], expected)
                self.assertEqual(row["actual"], expected)
                held_out += 1
            self.assertEqual(intact["after"] != intact["before"], 1 in law)
            if sum(law) == 1:
                self.assertNotEqual(intact["control_memory"], swapped["control_memory"])
                self.assertNotEqual(intact["action"], swapped["action"])
                self.assertEqual(swapped["after"], swapped["before"])
        self.assertEqual(held_out, 16)

    def test_adaptation_chooses_probes_for_each_observation(self):
        experiment = self.report["diagnosis"]["adaptive_branching"]
        self.assertEqual(experiment["minimum_adaptive_probes"], 2)
        self.assertIsNone(experiment["shortest_fixed_probes"])
        self.assertEqual(len(experiment["adaptive_runs"]), 4)
        for run in experiment["adaptive_runs"]:
            first, second = run["trace"]
            label = experiment["target_labels"][run["initial_state"]]
            self.assertEqual(first["action"], "branch")
            self.assertEqual(second["action"], "left" if label[0] == "0" else "right")
            self.assertEqual(run["inferred_label"], label)

    def test_pairwise_distinctions_do_not_guarantee_one_run_identification(self):
        experiment = irreversible_probes()
        result = diagnose(experiment)
        self.assertIsNone(result["minimum_adaptive_probes"])
        self.assertIsNone(result["shortest_fixed_probes"])
        for pair in combinations(sorted(experiment.initial), 2):
            pair_experiment = Experiment(experiment.actions, frozenset(pair),
                                         experiment.labels, experiment.transitions)
            pair_result = diagnose(pair_experiment)
            self.assertEqual(pair_result["minimum_adaptive_probes"], 1)
            self.assertEqual(len(pair_result["shortest_fixed_probes"]), 1)

    def test_structural_twins_share_a_behavioral_label(self):
        structural = diagnose(hidden_twins(structural_target=True))
        behavioral = diagnose(hidden_twins(structural_target=False))
        self.assertIsNone(structural["minimum_adaptive_probes"])
        self.assertEqual(structural["reachable_beliefs"], 1)
        self.assertEqual(behavioral["minimum_adaptive_probes"], 0)
        self.assertEqual(behavioral["shortest_fixed_probes"], [])
        self.assertEqual({run["inferred_label"] for run in behavioral["adaptive_runs"]}, {"identity_response"})

    def test_rank_counts_worst_case_and_allows_initially_uninformative_probe(self):
        experiment = Experiment(
            ("step",), frozenset({"a0", "b0"}),
            {"a0": "a", "a1": "a", "b0": "b", "b1": "b"},
            {"a0": ((0, "a1"),), "a1": ((0, "a1"),), "b0": ((0, "b1"),), "b1": ((1, "b1"),)},
        )
        _, ranks, _ = adaptive_policy(experiment)
        self.assertEqual(ranks[experiment.initial], 2)
        self.assertEqual(diagnose(experiment)["shortest_fixed_probes"], ["step", "step"])

    def test_report_verification_rejects_altered_census(self):
        self.assertEqual(verify_formation_report(self.report), 66282)
        report = deepcopy(self.report)
        report["memory"]["census"][-1]["predictive_tables"] += 1
        with self.assertRaisesRegex(EvidenceError, "predictive_tables differs"):
            verify_formation_report(report)
