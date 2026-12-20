import unittest
from itertools import product
from random import Random

from local_self_modeling import anonymous_clock as clock
from local_self_modeling import anonymous_clock_checks as checks
from local_self_modeling.anonymous_capacity import replay
from local_self_modeling.anonymous_exact import expand
from scripts import audit_anonymous_clock as other


class ClockTests(unittest.TestCase):
    def verify(self, table, n, record, repeating=False):
        self.assertEqual(set(record["z"]), {0, 1})
        self.assertEqual(len(record["local"]), n)
        self.assertTrue(record["word"])
        self.assertEqual(replay(expand(dict(slots=table)), record["r"], record["z"],
                                record["initial"], record["local"], record["word"]), record["final"])
        if repeating:
            self.assertEqual(record["final"], [record["initial"], record["local"]])
        else:
            self.assertLess(record["skipped"], n)
            self.assertEqual(len(record["word"]), 3*n-1)
            q = record["scan_start"]
            for _ in range(record["skipped"]):
                q = table[2*q]//4
            self.assertEqual(q, record["initial"])

    def test_all_small_periods(self):
        for p in (1, 2, 3):
            finite = 0
            for word in product(checks.ALPHABET, repeat=p):
                table = clock.slots(word)
                self.verify(table, 2, clock.challenge(2, table))
                cycle = clock.failure_cycle(2, table)
                if cycle:
                    self.verify(table, 2, cycle, True)
                else:
                    finite += 1
            self.assertEqual(finite, 24 if p == 3 else 0)
        self.assertEqual(checks.shortest(2)["finite"], other.census(2))

    def test_backward_words(self):
        for n in (2, 3, 4):
            self.assertEqual(checks.window(n)["layers"], other.backwards(n))
            self.assertEqual(checks.parity(n, 4)["counts"], other.parity_counts(n, 4))

    def test_short_and_fast(self):
        for n in (2, 3, 4, 5, 12, 31):
            for word in (clock.short_word(n), clock.fast_word(n)):
                table = clock.slots(word)
                self.assertIsNone(clock.failure_cycle(n, table))
                self.assertEqual(expand(dict(slots=table)), other.direct_table(n, len(word) == 2*n-1))
            table = clock.slots(clock.fast_word(n))
            record = clock.challenge(n, table, 1)
            self.assertEqual(record["skipped"], n-1)
            self.verify(table, n, record)

    def test_unequal_transient_and_period(self):
        random = Random(730)
        for n in (2, 3, 8, 29):
            for size in (1, 2*n-2, 4*n+1):
                for _ in range(8):
                    table = []
                    for _ in range(size):
                        q = random.randrange(size)
                        table.extend(4*q+random.randrange(4) for _ in range(2))
                    self.verify(table, n, clock.challenge(n, table, size-1))
                    if size < 2*n-1:
                        self.verify(table, n, clock.failure_cycle(n, table), True)

    def test_inadmissible_tables(self):
        for table in ([], [0], [0, 4], [8, 3, 0, 1], [2, -1], [False, 1], [0, 4, 6, 6]):
            with self.assertRaises(ValueError):
                clock.challenge(3, table)
        with self.assertRaises(ValueError):
            clock.challenge(2, [0, 1], 1)
        with self.assertRaises(ValueError):
            clock.slots([(0, 4)])
        with self.assertRaises(ValueError):
            clock.fast_word(1)
