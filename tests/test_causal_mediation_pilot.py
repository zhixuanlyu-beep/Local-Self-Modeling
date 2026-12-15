import json
import unittest
from pathlib import Path
from local_self_modeling.causal_mediation_pilot import study

class CausalMediationPilotTest(unittest.TestCase):
    def test_frozen_pilot_and_behavioral_twins(self):
        s = study()
        expected = json.loads((Path(__file__).resolve().parents[1] /
                               "results/causal-mediation-pilot.json").read_text())
        self.assertEqual(s, expected)
        self.assertEqual(s["held_out_matrices"], 7 * 6 * 4 - 1)
        self.assertEqual(s["model"], s["compiled_policy"])
        self.assertEqual(s["action_wire_spoof"], s["one_coordinate"])
        self.assertEqual(s["predicted_error_pattern"], s["intervention_cases"])

    def test_identity_shortcut_count_via_group_action(self):
        # GL(3,2) fixes zero and acts transitively on the seven nonzero vectors.
        # For a given nonzero vector there are 168/7 maps fixing it; exclude I.
        count = 8 * (167 + 7 * (168 // 7 - 1))
        self.assertEqual(study()["identity_only"], count)

if __name__ == "__main__":
    unittest.main()
