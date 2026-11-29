import unittest

from local_self_modeling.causal_attribution import attribution_body, identify
from local_self_modeling.causal_attribution_study import control_cases, study_regime
from local_self_modeling.evidence import EvidenceError


class CausalAttributionTests(unittest.TestCase):
    def test_free_regime_has_closed_ambiguity_for_every_command_and_receipt(self):
        case = study_regime("free", None)
        self.assertEqual(len(case["ambiguity_closure"]), 4)
        self.assertEqual(identify(attribution_body("free"), lambda _: self.fail("unexpected probe")), (None, ()))

    def test_held_and_anchored_strategies_replay_every_physical_branch(self):
        held = study_regime("held", 2)
        anchored = study_regime("anchored", 1)
        self.assertEqual(len(held["synthesized_runs"]), 8)
        self.assertEqual(len(anchored["synthesized_runs"]), 4)
        with self.assertRaisesRegex(EvidenceError, "contradicts"):
            identify(attribution_body("anchored"), lambda _: 9)

    def test_violating_the_hold_can_imitate_a_valid_run_with_another_effect(self):
        broken = control_cases()["silently_broken_hold"]
        self.assertNotEqual(broken["incorrect_difference"], broken["true_effect"])
        self.assertEqual({trace["effect"] for trace in broken["compliant_aliases"]}, {1})


if __name__ == "__main__":
    unittest.main()
