"""Independent menu counts, lower bounds and policy replay for the new controls."""

from collections import Counter
from functools import cache
from itertools import combinations, product
import json
import unittest

from local_self_modeling import goal_relation
from local_self_modeling import protocol_ablation as lab


def menu_census(profiles):
    """Include or skip each probe, carrying still-confusable body pairs."""
    unresolved = tuple(sum(1 << i for i, (a, b) in enumerate(combinations(profiles, 2))
                           if a[q] == b[q]) for q in lab.TABLES)

    @cache
    def count(q, pairs):
        if not pairs:
            return 2 ** (16 - q), 0
        if q == 16:
            return 0, 17
        left, x = count(q + 1, pairs)
        right, y = count(q + 1, pairs & unresolved[q])
        return left + right, min(x, y + 1)

    return count(0, (1 << 120) - 1)


def possible(profiles, depth):
    """Independent depth-limited search using tuples, not candidate masks."""
    outcomes = set(profiles[0])
    if 16 - max(map(Counter(profiles[0]).get, outcomes)) == 1:
        return depth >= 15  # one distinguished body per query

    @cache
    def fits(remaining, budget):
        if len(remaining) <= 1:
            return True
        if len(remaining) > len(outcomes) ** budget:
            return False
        for a in range(16):
            groups = {}
            for b in remaining:
                groups.setdefault(profiles[b][a], []).append(b)
            if len(groups) < 2:
                continue
            if all(fits(tuple(s), budget - 1)
                   for s in sorted(groups.values(), key=len, reverse=True)):
                return True
        return False

    return fits(tuple(range(16)), depth)


class ProtocolAblation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(lab.RESULT.read_text())
        cls.channels = cls.data['block_channels']

    def test_replay(self):
        self.assertEqual(lab.evidence(), self.data)

    def test_all_menus_and_adaptive_optima(self):
        self.assertEqual(len(self.channels), 52)
        for labels, report in self.channels.items():
            with self.subTest(labels=labels):
                profiles = [tuple(labels[lab.block_score(b, a)] for a in lab.TABLES)
                            for b in lab.TABLES]
                distance, u, v = min(
                    (sum(i != j for i, j in zip(profiles[x], profiles[y])), x, y)
                    for x, y in combinations(lab.TABLES, 2))
                self.assertEqual((distance, [u, v]), (report['full_distance'], report['nearest_pair']))
                n, size = menu_census(profiles)
                self.assertEqual(n, report['identifying_menus'])
                self.assertEqual(n == 0, labels == labels[::-1])
                if not n:
                    self.assertEqual({frozenset(c) for c in report['classes']},
                                     {frozenset(i for i, t in enumerate(profiles) if t == s)
                                      for s in profiles})
                    continue
                menu = report['shortest_fixed']
                self.assertEqual(len(menu), size)
                self.assertEqual(len({tuple(p[a] for a in menu) for p in profiles}), 16)
                depth = report['worst_adaptive']
                self.assertFalse(possible(profiles, depth - 1))
                for b, symbols in enumerate(profiles):
                    tree = report['tree']
                    for _ in range(depth):
                        if isinstance(tree, int):
                            break
                        a, branches = tree
                        tree = branches[symbols[a]]
                    self.assertEqual(tree, b)
                    self.assertEqual(lab.freeze(tree), b)

    def test_what_partially_identifiable_means(self):
        failures = {k for k, v in self.channels.items() if not v['identifying_menus']}
        self.assertEqual(failures, {'00000', '00100', '01010', '01110', '01210'})
        self.assertEqual(sum(v['worst_adaptive'] < len(v['shortest_fixed'])
                             for v in self.channels.values() if v['identifying_menus']), 24)
        self.assertEqual(Counter(v['full_distance'] for v in self.channels.values()),
                         {0: 5, 2: 10, 4: 3, 6: 14, 8: 20})
        for k in failures:
            data = self.channels[k]
            relations = [[goal_relation.frozen(b)['relations'] for b in cls]
                         for cls in data['classes']]
            self.assertEqual(data['both_relations'],
                             all(len(set(map(tuple, rs))) == 1 for rs in relations))
            self.assertEqual(data['relations_equal_observable'],
                             all(len({a == b for a, b in rs}) == 1 for rs in relations))

    def test_no_calibrated_direction(self):
        for b, a in product(lab.TABLES, repeat=2):
            self.assertEqual(lab.block_score(b, a), 4 - lab.block_score(b ^ 15, a))

    def test_corrupt_and_missing_receipts(self):
        for entry in self.data['addressed_errors']:
            f, e = entry['flips'], entry['erasures']
            self.assertEqual(entry['adaptive'], 4 * (f + 1) + f + e)
            self.assertEqual(entry['fixed'], 4 * (2 * f + e + 1))
        # Body 0 never needs command 1. One corrupted first success suffices
        # to publish a false complementary relation under the old update.
        stale = goal_relation.update(0, 0, 0, False)
        _, _, published = goal_relation.probe(0, 0, stale, 1)
        self.assertGreaterEqual(published, 5)
        self.assertFalse(goal_relation.valid(0, 0, published))

    def test_ternary_histogram_and_capacity(self):
        for row in self.data['ternary_commands']:
            # Per question: 4 sets hit immediately, 2 hit second, and
            # the last command is deduced or actually tested.
            hist = Counter(sum(p) for p in product(
                [1] * 4 + ([2, 2, 3, 3] if row['allow_empty'] else [2] * 3), repeat=4))
            self.assertEqual(row['probe_histogram'], {str(k): v for k, v in hist.items()})
            self.assertEqual(row['frozen_outputs'], (3 + row['allow_empty']) ** 4)
