"""Alignment policy, backward population assignment and boundary controls."""
from copy import deepcopy
from itertools import product
from random import Random
import unittest

from local_self_modeling import anonymous_alignment as alignment
from local_self_modeling import anonymous_alignment_checks as checks
from local_self_modeling import anonymous_population as population
from local_self_modeling.validation import canonical_json, read_json
from scripts import audit_anonymous_alignment as audit


class AlignmentTests(unittest.TestCase):
    def test_population_against_numbered_worlds(self):
        # Include histories in which the next read differs from the last write.
        for n, k, r in [(2, 2, 0), (3, 2, 1), (4, 3, 0)]:
            worlds = {(z, bits) for z, bits in product(range(1 << n), repeat=2)
                      if z % (1 << k) not in (0, (1 << k)-1)}

            def visit(events, current):
                need, dual = population.minimum(population.summarize(events, r))
                self.assertEqual(bool(current), need <= n and dual <= k)
                if not current:
                    with self.assertRaises(ValueError):
                        population.realize(n, k, events, r)
                else:
                    z, bits, word = population.realize(n, k, events, r)
                    self.assertEqual(set(z[:k]), {0, 1})
                    for (i, g), (m, goal, a, b) in zip(word, events, strict=True):
                        self.assertEqual((g, bits[i]), (goal, m))
                        self.assertLess(i, k if g else n)
                        self.assertNotEqual(a, z[i] ^ (g*r))
                        bits[i] = b
                    self.assertIn((sum(x << j for j, x in enumerate(z)),
                                   sum(x << j for j, x in enumerate(bits))), current)
                if len(events) == 3:
                    return
                for m, g, a, b in product(range(2), repeat=4):
                    following = {(z, bits ^ ((m ^ b) << i)) for z, bits in current
                                 for i in range(k if g else n) if (bits >> i) % 2 == m
                                 and a != (z >> i) % 2 ^ (r*g)}
                    visit(events+[(m, g, a, b)], following)

            visit([], worlds)

    def test_held_mark_requires_second_question(self):
        first = alignment.Policy().advance(0, 1, 1)
        self.assertEqual(first.goal(), 1)
        held = first.advance(1, 1, 0)
        self.assertTrue(held.extra)
        self.assertEqual(held.goal(), 1)
        self.assertEqual(held._replace(extra=False).goal(), 0)
        self.assertFalse(held.advance(2, 1, 0).extra)
        for n in [3, 7, 39, 101]:
            row = checks.uncorrected(n)
            audit.control(row)
            for r in (0, 1):
                with self.assertRaises(ValueError):
                    population.realize(n, (n+1)//2, row["events"], r)

    def test_arbitrary_table_start_preserved(self):
        rng = Random(18311)
        for n, k in [(2, 2), (9, 5), (16, 8), (19, 9), (135, 68), (2048, 1025)]:
            for states in (1, 9, 64):
                rule = [rng.randrange(4*states) for _ in range(4*states)]
                start = rng.randrange(states)
                bit = rng.randrange(2)
                result = alignment.challenge(rule, n, k, start, bit)
                self.assertEqual(start, result["initial"])
                self.assertLessEqual(result["switch"], 2*min(n, 2*k-1))
                self.assertEqual(len(result["word"]), n+min(n, 2*k-1))
                q, z, local = start, result["z"], result["local"].copy()
                self.assertEqual(set(z[:k]), {0, 1})
                for i, g in result["word"]:
                    self.assertLess(i, k if g else n)
                    self.assertEqual(bit, local[i])
                    value = rule[4*q+2*bit+g]
                    self.assertNotEqual(value % 2, z[i] ^ (g*result["r"]))
                    local[i] = bit = value//2 % 2
                    q = value//4
                self.assertEqual([q, local], [result["final_shared"], result["final_local"]])

    def test_independent_replays_and_mutations(self):
        cases = read_json(canonical_json(list(checks.blocks())))
        self.assertEqual(len(cases), 211)
        audit.check_blocks(cases)
        changed = deepcopy(cases)
        changed[-1]["returns"][0][1] += 1
        for invalid in [cases[:-1], [*cases, cases[0]], changed]:
            with self.assertRaises(ValueError):
                audit.check_blocks(invalid)
        for a in range(2, 7):
            self.assertEqual(checks.frontier(a), audit.tree(a))
        self.assertEqual(audit.indexed(4), 2*4**8)
        for n, k in [(11, 6), (16, 8), (43, 20)]:
            example = read_json(canonical_json(alignment.trusted(n, k)))
            audit.verify_path(n, k, example, 0, 0)
            with self.assertRaises(ValueError):
                audit.verify_path(n, k, {**example, "switch": 0}, 0, 0)

    def test_invalid_arguments(self):
        for n, k in [(1, 1), (5, 1), (3, 4), (4, 3.0)]:
            with self.assertRaises(ValueError):
                alignment.trusted(n, k)
        for rule, start, bit in [([], 0, 0), ([0]*4, 1, 0), ([1]*4, 0, 2),
                                 ([4]*4, 0, 0), ([True]*4, 0, 0)]:
            with self.assertRaises(ValueError):
                alignment.challenge(rule, 4, 3, start, bit)
        with self.assertRaises(ValueError):
            population.realize(4, 3, [(0, 2, 0, 1)], 0)


if __name__ == "__main__":
    unittest.main()
