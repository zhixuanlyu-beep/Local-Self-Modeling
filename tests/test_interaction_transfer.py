from itertools import product
from pathlib import Path
import unittest

from local_self_modeling import interaction_learner as learner
from local_self_modeling import interaction_reference as ref
from local_self_modeling import interaction_transfer as study
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.validation import read_validation

ARCHIVE = Path(__file__).resolve().parents[1] / "results/interaction-transfer.json.gz"


class Fixture:
    def __init__(self, table):
        self.table = table
        self.seen = set()

    def __call__(self, address, command, goal):
        if not 0 <= address < len(self.table) or address in self.seen:
            raise AssertionError("invalid query")
        self.seen.add(address)
        return self.table[address] ^ command == goal


def bits(t, size):
    return tuple(t >> a & 1 for a in range(size))


class InteractionTests(unittest.TestCase):
    def test_replay(self):
        report = read_validation(ARCHIVE)
        self.assertEqual(ref.verify(report), 169)
        for data in report["studies"]:
            n = data["n"]
            self.assertEqual(data["families"], [list(f) for f in study.families(n)])
            for f, row in zip(data["families"], data["known"]):
                self.assertEqual(row, [learner.known_cost(n, f, u) for u in range(1 << n)])
            for (a, b), (cost, witness) in zip(product(data["families"], repeat=2), data["pairs"]):
                self.assertEqual(cost, learner.pair_cost(n, a, b))
                if witness:
                    _, _, first, second = witness
                    self.assertLessEqual(set(ref.invert(first, 1 << n)), set(a))
                    self.assertLessEqual(set(ref.invert(second, 1 << n)), set(b))

    def test_search_matches_archived_depths(self):
        # Small exhaustive regeneration. Full n=4 runs are available via the CLI.
        for item in read_validation(ARCHIVE)["studies"][:2]:
            self.assertEqual(study.study(item["n"]), item)

    def test_corruption(self):
        report = read_validation(ARCHIVE)
        report["studies"][-1]["sequential"][-1][-1] -= 1
        with self.assertRaises(EvidenceError):
            ref.verify(report)

    def test_every_quadratic_and_every_mask_with_relabeling(self):
        terms = learner.family(4, 2)
        permutation = (6, 3, 11, 0, 10, 14, 7, 2, 15, 9, 1, 12, 5, 8, 13, 4)
        for mask in range(16):
            labels = tuple(x & ~mask for x in permutation)
            cost = learner.known_cost(4, terms, mask)
            for t in study.physical_tables(4, terms):
                expected = tuple(t >> x & 1 for x in permutation)
                fixture = Fixture(expected)
                self.assertEqual(learner.learn_known(4, terms, mask, labels, fixture), expected)
                self.assertEqual(len(fixture.seen), cost)

    def test_local_interactions_change_which_information_matters(self):
        # Linear terms and a path on four bits.
        path = (*learner.family(4, 1), 3, 6, 12)
        self.assertEqual([learner.known_cost(4, path, u) for u in (3, 5, 1, 2)], [13, 12, 10, 11])
        for u in range(16):
            for t in study.physical_tables(4, path):
                data = bits(t, 16)
                actual = learner.learn_known(4, path, u, [x & ~u for x in range(16)], Fixture(data))
                self.assertEqual(actual, data)

    def test_online_tight_paths_and_constant_branch(self):
        for n in range(2, 8):
            size = 1 << n
            for e, d in product(range(1, n), repeat=2):
                old, new = learner.family(n, e), learner.family(n, d)
                for first in ((0,) * size, (0, 1) * (size // 2)):
                    # Coordinates 0 and 1 of the same body.
                    second = tuple((i >> 1) & 1 for i in range(size))
                    one, two = Fixture(first), Fixture(second)
                    observed = learner.learn_first(n, old, new, one)
                    self.assertEqual(observed, first)
                    self.assertEqual(learner.learn_second(n, old, new, observed, two), second)
                    self.assertEqual(len(one.seen) + len(two.seen), learner.pair_cost(n, old, new))
                    self.assertEqual(len(two.seen), size - 1 - int(e + d < n and any(first)))

    def test_balanced_nonlinear_feature_is_not_a_coordinate(self):
        old = new = learner.family(4, 2)
        _, _, f, g = study.witness(16, old, new)
        first, second = bits(f, 16), bits(g, 16)
        self.assertEqual((sum(first), sum(second), (f & g).bit_count()), (8, 8, 5))
        self.assertEqual(learner.learn_second(4, old, new, first, Fixture(second)), second)
        shortcut = learner.learn_known(4, new, 14, first, Fixture(second))
        self.assertEqual(sum(x != y for x, y in zip(shortcut, second)), 2)

    def test_degree_and_encoding_violations(self):
        old, new = learner.family(4, 1), learner.family(4, 2)
        first = bits(study.monomial(16, 1), 16)
        higher = bits(study.monomial(16, 14), 16)
        changed = list(bits(study.monomial(16, 2), 16))
        changed[0], changed[3] = changed[3], changed[0]
        for truth in (higher, changed):
            output = learner.learn_second(4, old, new, first, Fixture(truth))
            self.assertEqual(sum(x != y for x, y in zip(output, truth)), 2)

    def test_malformed_inputs(self):
        terms = learner.family(3, 1)
        for bad in ((0, 1), (*terms, 7), (0, 1, 2, 4, 8, 7)):
            with self.assertRaises(ValueError):
                learner.known_cost(4, bad, 1)
        for labels in ((0,) * 8, tuple(range(8)), (0, 2, 4, 6)):
            with self.assertRaises(ValueError):
                learner.learn_known(3, terms, 1, labels, lambda *_: True)
        with self.assertRaises(ValueError):
            learner.learn_first(3, terms, terms, lambda *_: None)
        with self.assertRaises(ValueError):
            learner.learn_second(3, terms, terms, [0], lambda *_: True)
