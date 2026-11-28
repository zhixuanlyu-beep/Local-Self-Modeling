import unittest

from local_self_modeling.research_closure import FiniteBody, belief_game, bounded_blackout, causal_fixed_points, knowledge_policies
from local_self_modeling.research_closure_study import graph_from_rows, switches, time_unrolled_bound


class ResearchClosureTests(unittest.TestCase):
    def test_same_body_under_distinct_operating_rules(self):
        body = switches()
        graph, known, allowed = belief_game(body)
        self.assertIsNone(body.readout(body.initial))
        self.assertEqual(knowledge_policies(graph, known, allowed)["first"][body.initial], 1)
        idle = {state: {0: row[0]} for state, row in graph.items()}
        self.assertNotIn(body.initial, knowledge_policies(idle, known)["first"])

    def test_permanent_tail_does_not_imply_reaching_the_invariant(self):
        graph = graph_from_rows((((0, 1),), ((2,),), ((2,),)))
        result = knowledge_policies(graph, {0, 2})
        self.assertIn(0, result["durable"])
        self.assertNotIn(0, result["reach_invariant"])

    def test_hidden_rewrite_and_protected_measurement_share_one_game(self):
        states = frozenset({"a", "b"})
        rewrite = ((0, "a"), (0, "b"))
        body = FiniteBody(("run", "protect"), states, {"a": "0", "b": "1"}, {
            "a": (rewrite, ((0, "a"),)),
            "b": (rewrite, ((1, "b"),)),
        })
        graph, known, _ = belief_game(body)
        self.assertEqual(body.observation(frozenset({"a"}), 0), {0: states})
        self.assertEqual(knowledge_policies(graph, known)["durable"][states], 1)
        ordinary = {state: {0: row[0]} for state, row in graph.items()}
        self.assertNotIn(states, knowledge_policies(ordinary, known)["first"])

    def test_preservation_requires_every_feedback_branch_to_stay_legal(self):
        graph = graph_from_rows((((0,), (1, 2)), ((1,), (1,)), ((2,), (2,))))
        known = {1, 2}
        self.assertIn(0, knowledge_policies(graph, known)["first"])
        self.assertNotIn(0, knowledge_policies(graph, known, {0, 1})["first"])

    def test_blackout_bound_and_self_negating_forecast(self):
        graph = graph_from_rows((((1,),), ((2,),), ((0,),)))
        for limit in range(4):
            result, _ = bounded_blackout(graph, {0}, limit)
            self.assertEqual(result, time_unrolled_bound(graph, {0}, limit))
        self.assertEqual(causal_fixed_points((1, 0)), ())
        self.assertEqual(causal_fixed_points((0, 1)), (0, 1))


if __name__ == "__main__":
    unittest.main()
