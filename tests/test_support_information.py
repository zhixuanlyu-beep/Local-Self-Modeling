from itertools import combinations, product
from pathlib import Path
from random import Random
from unittest import TestCase

from local_self_modeling.composition_delivery_feedback import game
from local_self_modeling.support_game import dominates, projection, replay_policy, solve
from local_self_modeling.support_information import codebook, feasible, fixture, tape_check
from local_self_modeling.support_panel import Panel, catalogue, choices
from local_self_modeling.validation import read_validation

SINGLE = ((0,), (1,))


class SupportGame(TestCase):
    def test_pair_sums_can_dominate_without_coordinate_order(self):
        self.assertTrue(dominates((0, 2, 2), (1, 1, 1)))
        self.assertFalse(dominates((1, 1, 1), (0, 2, 2)))
        self.assertEqual(projection((1, 1, 1), (0, 0, 1)), (1, 1, 0))
        self.assertEqual(projection((1, 1, 0), (0, 0, 1)), (0, 0, 0))
        self.assertIsNone(projection((1, 1, 1, 1), (0, 0, 1, 1)))

    def test_static_tapes(self):
        for group, intersection in tape_check():
            self.assertEqual(bool(intersection), len(group) < 4)

    def test_three_laws_pairwise_win_then_joint_failure(self):
        laws = [((0, 0), (1, 0), 0), ((0, 0), (0, 1), 0),
                ((1, 1, 1, 1), (1, 1, 0, 0), 0)]
        for reduced in (False, True):
            self.assertEqual([solve(p, SINGLE, 1, reduced=reduced)["depth"]
                              for p in combinations(laws, 2)], [4, 1, 1])
            self.assertIsNone(solve(laws, SINGLE, 1, reduced=reduced)["depth"])
            self.assertEqual(solve(laws, SINGLE, 0, reduced=reduced)["depth"], 2)

    def test_four_laws_identical_support_can_cost_a_step(self):
        laws = [((0, 0), (0, 1), 0), ((0, 0), (1, 0), 0),
                ((0, 1, 0, 0), (0, 0, 1, 1), 0),
                ((1, 1, 0, 0), (1, 0, 0, 1), 0)]
        raw = solve(laws, SINGLE, 1, reduced=False)
        reduced = solve(laws, SINGLE, 1, reduced=True)
        self.assertEqual([raw["depth"], reduced["depth"]], [4, 5])
        self.assertEqual(raw["actions"][1], 0)
        self.assertEqual([raw["actions"][raw["graph"][1][0][r]] for r in (0, 1)], [0, 1])
        self.assertEqual(list(reduced["graph"][1][0]), [(0, 1, 2, 3)])
        for result, mode in [(raw, False), (reduced, True)]:
            replay_policy(laws, SINGLE, 1, result, reduced=mode)

    def test_analytic_modes_against_all_received_words(self):
        for f in (1, 2, 3, 4):
            for m, k in product(range(f+1), repeat=2):
                self.assertEqual(feasible(f, m, k, enumerate_tapes=True), m == k)
                self.assertTrue(all(len(w) == 2*f+2 for w in codebook(f, k)))

    def test_four_law_deadline(self):
        laws, menu = fixture(1)
        self.assertEqual(solve(laws, menu, 0, reduced=True)["depth"], 8)
        self.assertEqual(game(laws, menu, 1)[0], 8)
        self.assertIsNone(solve(laws, menu, 1, reduced=True)["depth"])

    def test_independent_filters_and_older_game(self):
        rng = Random(3454)
        laws, sizes, moves = catalogue()
        self.assertEqual((len(laws), sizes.count(1)), (148, 4))
        for w, f in product((1, 2), (0, 1)):
            menu = [(a,)*w for a in (0, 1)]
            full = Panel(moves, w, False)
            oracle = Panel(moves, w, True)
            for _ in range(24):
                ids = tuple(rng.sample(range(len(laws)), 4))
                machines = [laws[i] for i in ids]
                self.assertEqual(full.depth(ids, f), game(machines, menu, f)[0])
                self.assertEqual(oracle.depth(ids, f),
                                 solve(machines, menu, f, reduced=True)["depth"])
        with self.assertRaises(ValueError):
            full.depth((1, 2), 2)

    def test_independent_replay_of_every_projected_cost_gap(self):
        path = Path(__file__).resolve().parents[1] / "results/support-information.json.gz"
        results = read_validation(path)["result"]
        laws, sizes, _ = catalogue()
        for w, expected in [(1, 13), (2, 6)]:
            archive = results["panels"][f"length_{w}_errors_1"]
            triple = bytes.fromhex(archive["3"]["depths"])
            self.assertEqual(len(triple), 2*529396)
            self.assertEqual(triple[::2], triple[1::2])
            quadruple = bytes.fromhex(archive["4"]["depths"])
            self.assertEqual(len(quadruple), 2*62353)
            count = 0
            for i, ids in enumerate(choices(sizes, 4)):
                a, b = quadruple[2*i:2*i+2]
                if a != b:
                    count += 1
                    machines = [laws[j] for j in ids]
                    for reduced, depth in enumerate((a, b)):
                        menu = [(x,)*w for x in (0, 1)]
                        exact = solve(machines, menu, 1, reduced=bool(reduced))
                        self.assertEqual(exact["depth"], depth or None)
                        if depth:
                            replay_policy(machines, menu, 1, exact, reduced=bool(reduced))
            self.assertEqual(count, expected)
