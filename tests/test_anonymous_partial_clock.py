import unittest
from itertools import product
from random import Random

from local_self_modeling import anonymous_partial_clock as mixed
from local_self_modeling import anonymous_partial_clock_checks as checks
from local_self_modeling.anonymous_clock import fast_word, short_word, slots
from local_self_modeling.anonymous_exact import expand
from scripts import audit_anonymous_partial_clock as other


class PartialClockTests(unittest.TestCase):
    def check(self, n, k, table, witness, length=None):
        word = witness["word"]
        self.assertTrue(word)
        if length is None:
            self.assertEqual([witness["initial"], witness["local"]], witness["final"])
        else:
            self.assertEqual(length, len(word))
        other.witness(dict(n=n, k=k, states=len(table)//2, maximum=len(word),
                           rule=expand(dict(slots=table)), witness=witness))

    def test_two_proofs(self):
        self.assertEqual(checks.boundary(), [4, 20, 74, 102, 90, 106, 122, 122])
        self.assertEqual(other.boundary(), [4, 20, 74, 48, 44, 44])
        self.assertEqual(checks.period_counts(3, 2)["counts"], other.census(3, 2))
        for k in (3, 4):
            self.assertEqual(checks.coverage(k, 6)["counts"], other.greedy(k, 6))

    def test_every_shortest_period(self):
        for n, k in ((3, 2), (5, 3), (8, 7)):
            seen = set()
            word = fast_word(k)
            for shift in range(2*k):
                for reflection in (0, 1):
                    table = slots([(a ^ reflection, b ^ reflection)
                                   for a, b in word[shift:]+word[:shift]])
                    seen.add(tuple(table))
                    for r in (0, 1):
                        result = mixed.analyze(n, k, table, r)
                        self.assertEqual(result["maximum"], 3*k-1+2*k*(n-k))
                        self.check(n, k, table, result["witness"], result["maximum"])
            self.assertEqual(len(seen), 4*k)
            for p, up, other_sign in product((0, 1), repeat=3):
                table = slots(short_word(k, p, up, other_sign))
                result = mixed.analyze(n, k, table, p)
                self.assertIsNone(result["maximum"])
                self.check(n, k, table, result["witness"])

    def test_division_and_worst_start(self):
        for n, k in ((2, 2), (6, 4), (15, 3), (20, 11)):
            for h in (k, k+1, k+2, n, n+5):
                table = slots(fast_word(h))
                for r in (0, 1):
                    expected = mixed.cost(n, k, h)
                    self.assertEqual(mixed.analyze(n, k, table, r, False), expected)
                    self.check(n, k, table, mixed.attaining(n, k, h, r), expected)
            table = slots(fast_word(n))
            result = mixed.challenge(n, k, table, n-k+1)
            self.assertEqual((result["initial"], result["skipped"]), (n, k-1))
            self.check(n, k, table, result, 2*n+k-1)

    def test_arbitrary_successor_map(self):
        gen = Random(761)
        for n, k in ((3, 2), (5, 4), (10, 2), (15, 9), (17, 17)):
            for period in (1, 2*k-1, 5*n):
                for _ in range(12):
                    table = []
                    for _ in range(period):
                        p = 4*gen.randrange(period)
                        table.extend(p+gen.randrange(4) for _ in range(2))
                    start = gen.randrange(period)
                    result = mixed.challenge(n, k, table, start)
                    self.check(n, k, table, result, 2*n+k-1)
                    q = start
                    for _ in range(result["skipped"]):
                        q = table[2*q]//4
                    self.assertEqual(q, result["initial"])
                    self.assertLess(result["skipped"], k)
                    singles = [i for i, g in result["word"] if i >= k]
                    self.assertEqual(len(singles), len(set(singles)))
                    self.assertEqual(len(singles), result["fresh"])
                    if n > k and period < 2*k:
                        paths = [mixed.analyze(n, k, table, r) for r in (0, 1)]
                        self.assertTrue(any(item["maximum"] is None for item in paths))
                        for item in paths:
                            self.check(n, k, table, item["witness"], item["maximum"])

    def test_holds_still_require_endpoints(self):
        self.assertEqual(mixed.fewest_fresh(2, 0, [(2, 2)]*2+[(0, 0)])[0], 1)
        self.assertEqual(mixed.fewest_fresh(2, 0, [(2, 2)]*2+[(1, 1)])[0], 0)
        self.assertEqual(mixed.fewest_fresh(2, 0, [(2, 2)]*8)[0], 6)
        self.assertEqual(mixed.fewest_fresh(2, 1, [(2, 2)]*8)[0], 0)

    def test_invalid_data(self):
        for n, k, h in ((1, 1, 1), (3, 1, 5), (4, 5, 5), (7, 5, 4), (4.0, 3, 3)):
            with self.assertRaises(ValueError):
                mixed.attaining(n, k, h)
        for table in ([], [0], [4, 3, 0, 0], [False, 1]):
            with self.assertRaises(ValueError):
                mixed.challenge(4, 3, table)
        with self.assertRaises(ValueError):
            mixed.analyze(4, 3, [0, 0], 2)
        with self.assertRaises(ValueError):
            mixed.challenge(4, 3, [0, 0], 1)


if __name__ == "__main__":
    unittest.main()
