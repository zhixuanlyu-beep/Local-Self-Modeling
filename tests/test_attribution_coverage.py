import unittest

from local_self_modeling.attribution_coverage_study import (
    ROUTINGS, first_visits, incomplete_witness, observation_game, pair_bound, return_trace, shortest_walk,
)


class AttributionCoverageTests(unittest.TestCase):
    def test_opposite_first_moves_lose_without_return(self):
        left, right = (1, 2, 2, 2, 2, 2), (2, 1, 2, 2, 2, 2)
        self.assertEqual(shortest_walk(left, 0, 1), (0, 0))
        self.assertEqual(shortest_walk(right, 0, 1), (1, 0))
        self.assertIsNone(pair_bound(left, right))
        root, _, ranks, _ = observation_game(tuple(ROUTINGS.index(routing) for routing in (left, right)), can_return=True)
        self.assertEqual(ranks[root], 3)

    def test_return_repairs_a_fork_but_cannot_open_an_unreachable_mode(self):
        fork, closed = (1, 2, 1, 1, 2, 2), (0, 1, 0, 1, 2, 2)
        self.assertIsNone(shortest_walk(fork, 0, 1))
        self.assertEqual(set(first_visits(0, return_trace(fork, 0))), {0, 1, 2})
        partial = first_visits(0, return_trace(closed, 0))
        self.assertEqual(partial, (0, 1))
        self.assertEqual(incomplete_witness(partial)["omitted_mode"], 2)


if __name__ == "__main__":
    unittest.main()
