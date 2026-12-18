"""Cross-size checks of global state lower bounds and bounded damage."""
import unittest
from itertools import product

from local_self_modeling.anonymous_capacity import (from_blank, ranks, replay, strikes,
                                                    small_controller_checks)
from local_self_modeling.anonymous_faults import fault_game, one_sided, verify_path, witness
from local_self_modeling.anonymous_memory import adversary, machine, random_table, stress


class AnonymousMemoryTests(unittest.TestCase):
    def check_word(self, rule, q):
        cert = adversary(rule, q)
        n = len(rule)//4
        z = [0]*(2*n)+[1]*(2*n)
        self.assertEqual(q, cert["initial"])
        self.assertTrue(cert["cycle"])
        state = replay(rule, cert["reference"], z, q, ([1]*n+[0]*n)*2, cert["prefix"])
        self.assertEqual(state, replay(rule, cert["reference"], z, *state, cert["cycle"]))

    def test_all_single_state_tables(self):
        for rule in product(range(4), repeat=4):
            self.check_word(rule, 0)
        self.assertEqual(small_controller_checks(), dict(single=0, single_blank=0,
                                                         after_decoder_test=52488, two=[]))

    def test_prescribed_starts(self):
        for n in (2, 5, 15):
            for seed in range(20):
                rule = random_table(n, seed)
                for q in range(n):
                    self.check_word(rule, q)

    def test_disjoint_sinks_and_long_approach(self):
        for n in (1, 3, 18):
            def update(q, m, g):
                s = min(2*n-1, 2*q+m+1)
                return m ^ g, s % 2, s//2

            chain = machine(n, update)
            self.assertEqual(adversary(chain, 0)["entry"], 2*n-1)
            self.check_word(chain, 0)
            for q in range(n):
                self.check_word(stress(n, "toggle"), q)
        split = machine(5, lambda q, m, g: (0, m, 1+g if q == 0 else q))
        self.check_word(split, 0)

    def test_detect_bad_learner(self):
        for table in ([], [1], [-1, 0, 0, 0], [0, 4, 0, 0]):
            with self.assertRaises(ValueError):
                adversary(table)
        with self.assertRaises(ValueError):
            adversary(from_blank(), 2)
        with self.assertRaises(ValueError):
            one_sided(-1)

    def test_reset_and_recovery(self):
        self.assertEqual(one_sided(0), from_blank())
        cycle = [[0, 1], [0, 0]]
        self.assertEqual(replay(from_blank(), 0, [0, 1], 1, [0, 0], cycle), [1, [0, 0]])
        self.assertIsNone(ranks(from_blank(), (1, 1), 0)[1, 0, 0])
        with self.assertRaisesRegex(ValueError, "unbounded"):
            fault_game(from_blank(), (1, 1), 0, 1, arbitrary=True)
        for k in range(2, 11):
            for r in (0, 1):
                result = ranks(strikes(k), (k-1, 1, 2, 1), r)
                self.assertNotIn(None, result.values())
                self.assertEqual(max(result.values()), 3*k+3)

    def test_fault_bound(self):
        for k, b in product((2, 3, 5), range(4)):
            counts = (k-1, 1, 0, 1)
            n = k+1
            self.assertEqual(fault_game(one_sided(b), counts, 1, b)[:2],
                             [n+k+2*b, n+k+3*b])
            self.assertEqual(fault_game(strikes(k), counts, 0, b, True)[0],
                             n+b+2*k*(b+1))
            record = witness(n, k, b)
            if b:
                with self.assertRaisesRegex(ValueError, "too many"):
                    verify_path(one_sided(b), record["z"], 1, 0, [0]*n, record["online"], b-1, k)

    def test_wrong_goal_access(self):
        with self.assertRaisesRegex(ValueError, "out-of-domain"):
            verify_path(from_blank(), [0, 1, 1], 1, 0, [0]*3, [[2, 1]], 0, 2)
