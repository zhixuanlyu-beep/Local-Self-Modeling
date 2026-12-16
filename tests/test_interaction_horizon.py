from collections import Counter
from itertools import combinations, product
from pathlib import Path
from random import Random
import unittest

from local_self_modeling import horizon_learner as learner
from local_self_modeling import horizon_reference as ref
from local_self_modeling import interaction_horizon as study
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.interaction_learner import family
from local_self_modeling.interaction_transfer import physical_tables
from local_self_modeling.transfer_sequence import worst_cost
from local_self_modeling.validation import read_validation


def archive():
    return read_validation(Path(__file__).resolve().parents[1] / "results/interaction-horizon.json.gz")


class Receipt:
    def __init__(self, truth):
        self.truth = truth
        self.seen = set()

    def __call__(self, address, command, goal):
        if address in self.seen or not 0 <= address < len(self.truth):
            raise AssertionError("invalid or duplicate query")
        self.seen.add(address)
        return self.truth[address] ^ command == goal


def bits(size, word):
    return tuple(word >> j & 1 for j in range(size))


class HistoryTests(unittest.TestCase):
    def test_joint_depths(self):
        data = archive()
        self.assertEqual(data, study.evidence())
        self.assertEqual(ref.verify(data), 2184)
        for case in data["triples"]:
            nonlinear = sum(case["families"])
            if case["n"] == 3:
                # All even tables are degree <= 2 here. Such a task conveys
                # nothing about the encoding, regardless of its position.
                expected = 7 * nonlinear + worst_cost(3, 0, 3 - nonlinear)
            else:
                expected = 41 + int(nonlinear > 0)
            self.assertEqual(case["cost"], expected)

    def test_invalid_distributions(self):
        values = study.almost_uniform(5, 3)
        values[0] ^= 1
        with self.assertRaises(EvidenceError):
            ref.check_distribution(values, 5, [3] * 3, False)
        with self.assertRaises(ValueError):
            study.toggle(3, 0, 1)

    def test_alternative_history_at_every_unqueried_pair(self):
        for n in (4, 6):
            size = 1 << n
            for a, b in combinations(range(size), 2):
                permutation = study.toggle(n, a, b)
                self.assertEqual(len(set(permutation)), size)
                changed = [study.quadratic(y, n) ^ (y in (a, b)) for y in permutation]
                # Compile physical rows into address order and replay.
                at = dict(zip(permutation, changed))
                self.assertEqual([y for y in range(size) if at[y] != study.quadratic(y, n)],
                                 [a, b])

    def test_early_bounds_and_online_replay(self):
        rng = Random(57)
        for n, ds in ((3, [1, 1]), (4, [1, 2, 1]), (5, [2, 2, 2]),
                      (6, [2, 2, 2]), (7, [2, 2, 2, 2]), (8, [2, 2, 2])):
            fs = [family(n, d) for d in ds]
            bound = learner.early_cost(n, fs)
            size = 1 << n
            for trial in range(20):
                physical = list(range(size))
                if trial:
                    rng.shuffle(physical)
                tables = []
                for j, terms in enumerate(fs):
                    # Trial 0 forces alternate responses within every group.
                    masks = [1 << j] if not trial else [m for m in terms if rng.randrange(2)]
                    if trial == 1 or trial == 2 and not j:
                        masks = []
                    tables.append(tuple(sum(t & x == t for t in masks) % 2 for x in physical))
                probes = list(map(Receipt, tables))
                for j, result in enumerate(learner.early_learn(n, fs, probes.__getitem__)):
                    self.assertFalse(any(p.seen for p in probes[j + 1:]))
                    self.assertEqual(result, tables[j])
                used = sum(len(p.seen) for p in probes)
                self.assertLessEqual(used, bound)
                if trial == 0:
                    self.assertEqual(used, bound)
        with self.assertRaises(ValueError):
            learner.early_cost(4, [family(4, 2)] * 3)

    def test_all_joint_histograms_with_one_edge(self):
        # All 64^3 triples, reduced by simultaneous address permutations.
        terms = (*family(4, 1), 3)
        pool = physical_tables(4, terms)
        signatures = set()
        for left, right in product(pool, repeat=2):
            parts = (65535 ^ (left | right), left & ~right, right & ~left, left & right)
            for last in pool:
                signatures.add(tuple((p & h).bit_count() for h in (~last, last) for p in parts))
        self.assertEqual(len(signatures), 513)
        max_cost = 0
        for counts in signatures:
            labels = [j for j, count in enumerate(counts) for _ in range(count)]
            tables = [tuple(y >> i & 1 for y in labels) for i in range(3)]
            probes = list(map(Receipt, tables))
            result = learner.early_learn(4, [terms] * 3, probes.__getitem__)
            self.assertEqual(list(result), tables)
            max_cost = max(max_cost, sum(len(p.seen) for p in probes))
        self.assertEqual(max_cost, 42)

    def test_missing_pattern_reduces_other_probe_budgets(self):
        # The first implementation spent 14, 43 and 43 probes respectively.
        for n, words, expected in ((3, [0, 0], [5, 7]), (4, [0, 0, 0], [13, 13, 15]),
                                   (4, [0xAAAA, 0, 0], [15, 12, 14])):
            terms = family(n, 1) if n == 3 else (*family(n, 1), 3)
            probes = [Receipt(bits(1 << n, t)) for t in words]
            rows = list(learner.early_learn(n, [terms] * len(words), probes.__getitem__))
            self.assertEqual(rows, [p.truth for p in probes])
            self.assertEqual([len(p.seen) for p in probes], expected)

    def test_repeated_task_bounds(self):
        rng = Random(41)
        for n in range(3, 8):
            size = 1 << n
            for degree in range(1, n):
                terms = family(n, degree)
                physical = list(range(size))
                rng.shuffle(physical)
                learner_state = learner.RetainedSpan(n, terms)
                total = 0
                seen = []
                for k in range(1, 41):
                    masks = [m for m in terms if rng.randrange(2)]
                    truth = tuple(sum(m & x == m for m in masks) % 2 for x in physical)
                    if k % 4 == 0:
                        truth = tuple(a ^ b for a, b in zip(*seen[-2:]))
                    seen.append(truth)
                    query = Receipt(truth)
                    self.assertEqual(learner_state.learn(query), truth)
                    total += len(query.seen)
                    self.assertLessEqual(total, learner.bounds(n, terms, k)[1])
                    if k % 4 == 0:
                        self.assertLessEqual(len(query.seen), size - 2 ** (n - degree) + 1)
                if degree == 1:
                    low, high = learner.bounds(n, terms, 40)
                    self.assertLessEqual(low, worst_cost(n, 0, 40))
                    self.assertLessEqual(worst_cost(n, 0, 40), high)

    def test_eventual_increments_against_earlier_minimax(self):
        previous = read_validation(Path(__file__).resolve().parents[1] / "results/transfer-sequence.json.gz")
        for row in previous["cases"]:
            n = row["n"]
            if row["r"] or n < 2:
                continue
            slope, cutoff = learner.eventual(n, family(n, 1))
            values = row["costs"]
            self.assertLess(cutoff, len(values) - 1)
            for k in range(cutoff, len(values) - 1):
                self.assertEqual(values[k + 1] - values[k], slope)
        self.assertEqual(learner.eventual(4, family(4, 2)), (13, 10))
        self.assertEqual(learner.eventual(6, family(6, 5)), (63, 0))

    def test_star_and_minimum_distance(self):
        terms = (*family(4, 1), 3, 5, 9)
        counts = Counter(t.bit_count() for t in physical_tables(4, terms))
        self.assertEqual(min(w for w in counts if w), 4)
        state = learner.RetainedSpan(4, terms)
        used = 0
        for k in range(1, 31):
            table = bits(16, (0xAAAA, 0xCCCC, 0)[min(k - 1, 2)])
            query = Receipt(table)
            self.assertEqual(state.learn(query), table)
            used += len(query.seen)
            self.assertEqual(used, 13 * k + (2 if k == 1 else 3))
            self.assertEqual(used, learner.bounds(4, terms, k)[1])

    def test_changed_encoding_breaks_shortcut(self):
        model = learner.RetainedSpan(4, family(4, 2))
        first = bits(16, 0xAAAA)
        self.assertEqual(model.learn(Receipt(first)), first)
        second = first[:-2] + first[-2:][::-1]
        query = Receipt(second)
        estimated = model.learn(query)
        self.assertEqual(estimated, first)
        self.assertEqual(set(range(16)) - query.seen, {0, 14, 15})
        self.assertEqual(sum(a != b for a, b in zip(estimated, second)), 2)
