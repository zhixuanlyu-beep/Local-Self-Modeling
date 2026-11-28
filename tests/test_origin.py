from itertools import product
import json
from random import Random
import unittest

from local_self_modeling.origin import (
    SEED, assay, bottleneck, evolution, live_gates, memory, minimal_circuits, mutate,
    reward, witnesses,
)
from local_self_modeling.origin_reference import check_lineage, count_two_gates, rollout


class OriginTests(unittest.TestCase):
    def test_blank_has_no_predictor_and_no_acquisition(self):
        self.assertEqual(reward(SEED, True), 8)
        self.assertEqual(assay(SEED), [])
        self.assertEqual({memory(SEED[0], bits) for bits in product((0, 1), repeat=2)}, {(0, 0)})

    def test_equal_performance_allows_different_internal_mechanisms(self):
        candidates = witnesses()
        for name, genome in candidates.items():
            with self.subTest(name=name):
                score, predictors = rollout(genome, True)
                self.assertEqual(score, 16)
                self.assertEqual(predictors, assay(genome))
                self.assertEqual(bool(predictors), name == "factorized")
                self.assertEqual(rollout(genome, False), (8, []))
        self.assertEqual(live_gates(candidates["factorized"]), 2)
        self.assertEqual(live_gates(candidates["compact_direct"]), 2)

    def test_exact_counts_have_independent_checks(self):
        self.assertEqual(minimal_circuits(), count_two_gates())
        self.assertEqual(minimal_circuits(), {
            "perfect": 20, "predictive": 6, "without_predictive_gate": 14,
        })
        self.assertEqual(bottleneck(), {"examined": 4096, "perfect": 2, "predictive": 2})

    def test_mutation_has_one_locus_and_unplugged_signal_cannot_inform_action(self):
        random = Random(123)
        genome = SEED
        for _ in range(40):
            new = mutate(genome, random)
            old_loci = [*genome[0], *(value for gate in genome[1] for value in gate)]
            new_loci = [*new[0], *(value for gate in new[1] for value in gate)]
            self.assertEqual(sum(a != b for a, b in zip(old_loci, new_loci)), 1)
            self.assertEqual(rollout(new, False), (8, []))
            genome = new

    def test_a_reward_only_lineage_has_a_causal_predictor(self):
        settings = {"population": 12, "tournament": 3, "evaluations_per_seed": 600}
        result = evolution(settings, "reward", 4)
        self.assertEqual(result["first_predictor_lineage"][-1]["evaluation"], 506)
        check_lineage(json.loads(json.dumps(result["first_predictor_lineage"])), True)
