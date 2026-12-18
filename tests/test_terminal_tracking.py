from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling.frozen_action import solve as effect_control
from local_self_modeling.terminal_tracking import Controller, solve, policies, windows
from local_self_modeling.validation import read_validation
from scripts import audit_terminal_tracking as independent


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "results/terminal-tracking.json.gz"
        cls.archive = read_validation(path)["result"]

    def test_even_reduces_to_response(self):
        for gains in ((1, 2, 3), (F(3, 2), F(5, 2), F(7, 2), 4)):
            laws = [(1, b) for b in gains]
            for m, q in product(range(4), (0, F(1, 2), 1, F(7, 4))):
                dynamic = policies(gains, 2*m, q)
                self.assertEqual(dynamic, policies(gains, 2*m, q, False))
                for budget, row in enumerate(dynamic, 1):
                    self.assertTrue(row["attained"])
                    self.assertEqual(F(row["loss"]), effect_control(laws, m, 0, q, 1, budget)[0])

    def test_parity_family_beyond_archive(self):
        for m in (1, 2, 3, 10, 100):
            h, q = 2*m+1, F(2*m+1, 4)
            self.assertEqual(solve([1, 3, 4], h, q, 3)["loss"], "0")
            self.assertEqual(solve([1, 3, 4], h, q, 3, adaptive=False)["loss"], "1/7")

    def test_nonattainment_and_positive_noise(self):
        for h, q in ((1, 0), (3, F(1, 2)), (5, 1)):
            r = solve([1, 2], h, q, 2, offset=F(1, 10**15))
            self.assertEqual(r["infimum"], "0")
            self.assertFalse(r["attained"])
            self.assertEqual(F(r["loss"]), F(1, 10**15))
            self.assertGreater(F(r["peaks"][0]), 0)
        fixed = solve([1, 3, 4], 3, F(1, 2), 3, adaptive=False)
        adaptive = solve([1, 3, 4], 3, F(1, 2), 3)
        self.assertEqual(fixed["infimum"], adaptive["infimum"])
        self.assertNotEqual(fixed["attained"], adaptive["attained"])

    def test_joint_memory_and_displacement(self):
        gains = (1, F(3, 2), F(9, 4), F(27, 8))
        adaptive = solve(gains, 3, F(1, 2), 2)
        fixed = solve(gains, 3, F(1, 2), 2, adaptive=False)
        self.assertEqual([p["infimum"] for p in (adaptive, fixed)], ["1/4", "1/3"])
        self.assertFalse(adaptive["attained"] or fixed["attained"])

    def test_direct_plant_and_true_memory_cut(self):
        for gains, h, q, budget in (((1, 3, 4), 3, F(3, 4), 3),
                                     ((1, 2, 3, 4, 5, 6), 5, F(5, 4), 2)):
            for arm in (False, True):
                r = solve(gains, h, q, budget, adaptive=arm)
                learner = Controller(gains, h, q, r)
                # The entire learner is discarded before the late goal.
                fresh_decoder = Controller(gains, h, q, deepcopy(r))
                outcomes = {}
                for b, errors in product(gains, product((-q, F(0), q), repeat=h)):
                    states = [F(0)]
                    actions = []

                    def attach(t, u):
                        self.assertEqual(t, len(states))
                        self.assertLessEqual(abs(u), 1)
                        states.append(states[-1]+b*u)
                        actions.append(u)
                        return states[-1]+errors[t-1]

                    label = learner.learn(attach)
                    self.assertEqual(len(actions), h)
                    self.assertLess(label, budget)
                    for goal in (1, F(3, 7), 0, -1):
                        cmd = fresh_decoder.deliver(label, goal)
                        self.assertLessEqual(abs(cmd), 1)
                        self.assertLessEqual(abs(states[-1]+b*cmd-goal), F(r["loss"]))
                        key = label, goal
                        self.assertEqual(outcomes.setdefault(key, cmd), cmd)
                self.assertLessEqual(len(outcomes), 4*budget)

    def test_independent_boundaries_and_rejection(self):
        gains = (F(1), F(3), F(4))
        q = F(3, 4)
        self.assertEqual(independent.minimum_memory(gains, 3, q, F(0), 0, True), 3)
        self.assertGreater(independent.minimum_memory(gains, 3, q, F(0), 1, False), 3)
        row = solve(gains, 3, q, 3)
        row["peaks"][1] = "1/2"  # Both high gains can now produce exactly the same tape.
        with self.assertRaisesRegex(ValueError, "bad delivery"):
            independent.delivered(gains, 3, q, True, 3, row, F(0))

    def test_maximal_windows_and_summary(self):
        self.assertEqual(list(windows((1, 2, 3, 4), 1, F(1, 2))), [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(list(windows((1, 2, 3, 4), 0, F(0))), [(0, 1, 2, 3)])
        self.assertEqual(self.archive["strict_by_horizon"], {"3": 3, "5": 2})
        self.assertEqual(self.archive["counts"]["budgets"], 1920)
        self.assertEqual(self.archive["counts"]["positive_noise_open"], 44)

    def test_invalid_input_or_sensor(self):
        for gains in ([], [0], [1, 1], [2, 1]):
            with self.assertRaises(ValueError):
                solve(gains, 3, 0, 1)
        for h, q, m in ((-1, 1, 1), (1, -1, 1), (1, 1, 0)):
            with self.assertRaises(ValueError):
                solve([1], h, q, m)
        learner = Controller([1], 3, 0, solve([1], 3, 0, 1))
        with self.assertRaisesRegex(ValueError, "impossible sensor history"):
            learner.learn(lambda step, u: 100)
        with self.assertRaises(ValueError):
            learner.deliver(-1, 1)
