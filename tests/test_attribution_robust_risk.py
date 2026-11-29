import unittest

from local_self_modeling.attribution_robust_risk_study import CHAIN, direct_layers, has_two_move_tour, possible_graph, validate_witness


class AttributionRobustRiskTests(unittest.TestCase):
    def test_a_hub_can_force_at_least_three_moves_from_its_entry(self):
        star = (((1,), (2,)), ((0,), (0,)), ((0,), (0,)))
        graph = possible_graph(star)
        self.assertFalse(has_two_move_tour(graph, 0))
        self.assertTrue(has_two_move_tour(graph, 1))
        _, _, values = direct_layers(star, 0, 3, 2)
        self.assertEqual(values[-1][0], 6 ** 2)

    def test_two_rare_successes_attain_robust_gate_risk(self):
        for denominator in (3, 6):
            unit = 2 * denominator
            row = {"routing": CHAIN, "moves": 2, "probability": (unit ** 2 - 1, unit ** 2)}
            self.assertEqual(validate_witness(row, denominator)["probability"], row["probability"])


if __name__ == "__main__":
    unittest.main()
