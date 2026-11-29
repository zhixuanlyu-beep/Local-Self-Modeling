import unittest

from local_self_modeling.attribution_memory_study import frozen_census, group_decodes_effect, study_arm, task_for


class AttributionMemoryTests(unittest.TestCase):
    def test_success_on_selected_route_can_preserve_only_total(self):
        budgets, groups = frozen_census("action", task_for("action"), 2)
        self.assertEqual(budgets[1]["minimum_codes"], 2)
        self.assertTrue(any(not group_decodes_effect(partition) for partition in groups))

    def test_paired_action_forces_attribution_without_a_query(self):
        case = study_arm("paired_action", 2, {"minimum_probes": 2, "frozen_codes": 4,
                                               "controller_states": 7, "effect_required": True})
        self.assertEqual(len(case["feasible_partitions"]), 1)
        self.assertTrue(all(not row["correct"] for row in case["interventions"]["replacements"]))

    def test_joint_query_requires_more_codes_than_effect_alone(self):
        effect, _ = frozen_census("effect", task_for("effect"), 2)
        joint, _ = frozen_census("joint", task_for("joint"), 2)
        self.assertEqual((effect[-1]["minimum_codes"], joint[-1]["minimum_codes"]), (2, 4))


if __name__ == "__main__":
    unittest.main()
