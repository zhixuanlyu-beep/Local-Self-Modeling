from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling.one_bit_repair import WINNER, digits, error_step, upper
from local_self_modeling.one_bit_scan import DECODER, ENCODER, packed
from local_self_modeling.strike_threshold import witness
from local_self_modeling.validation import read_validation
from scripts import audit_one_bit as independent


class OneBitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "results/one-bit-repair.json.gz"
        cls.report = read_validation(path)
        cls.data = cls.report["result"]

    def test_restricted_and_relaxed_search(self):
        self.assertEqual(len(ENCODER)*len(DECODER), 256)
        self.assertEqual({f+d for f in ENCODER for d in DECODER}, set(range(256)))
        self.assertEqual(packed(0), 0o11111111)
        self.assertEqual(packed(7**8-1), 0o77777777)
        self.assertEqual(self.data["scan"][0], [0, 468380, []])
        self.assertEqual(sum(len(r[-1]) for r in self.data["scan"]), 20)
        self.assertEqual(len(self.data["rules"]), 320)
        self.assertEqual(min(row["base"] for row in self.data["rules"]), 18)
        for row in self.data["rules"]:
            self.assertEqual(row["repeat"], 10)
            independent.check_lower(row)

    def test_symbolic_upper_and_corrupted_values(self):
        rule = tuple(digits(*WINNER))
        self.assertEqual(list(rule), self.data["winner"])
        for r in (0, 1):
            potential = self.data["potential"][r]
            self.assertEqual(upper(rule, r, 10), potential)
            independent.check_upper(rule, r, potential)
            with self.assertRaises(ValueError):
                independent.check_upper(rule, r, [0]*128)
        bad = deepcopy(self.data["rules"][0])
        bad["witness"]["loop"] = []
        with self.assertRaises(ValueError):
            independent.check_lower(bad)

    def test_full_state_direct_bound(self):
        for n in (2, 3, 4):
            z = [0, 1]+[1]*(n-2)
            rule = digits(*WINNER)
            for r in (0, 1):
                values = self.data["potential"][r]

                def measure(s):
                    cells = independent.bits(s, n+5)
                    return values[independent.number(cells[:2]+cells[n:])] + 10*sum(
                        encoded != true for encoded, true in zip(cells[2:n], z[2:]))

                for s, i in product(range(1 << (n+5)), range(n+2)):
                    g, b = divmod(i, n)
                    nxt = error_step(s, n, b, g, z[b] ^ (r*g), rule)
                    if s != nxt:
                        self.assertGreater(measure(s), measure(nxt))

    def test_worst_path_extends_to_unseen_sizes(self):
        item = next(row for row in self.data["rules"]
                    if (row["flags"], row["auxiliary"]) == WINNER)
        example = item["witness"]
        core = independent.bits(example["initial"], 7)
        for n in (2, 3, 10, 100):
            m = example["old_code"]
            z = [0, 1]+[1-m]*(n-2)
            s = independent.number(core[:2]+(m,)*(n-2)+core[2:])
            word = list(example["prefix"])
            for i in range(2, n):
                word.extend([i+2]+example["loop"])
            word.extend(example["suffix"])
            for i in word:
                if i < 4:
                    g, b = divmod(i, 2)
                else:
                    b, g = i-2, 0
                after = error_step(s, n, b, g, z[b] ^ (g*example["relation"]), self.data["winner"])
                self.assertNotEqual(after, s)
                s = after
            self.assertEqual(len(word), 10*n-2)

    def test_strikes_beyond_exact_graph_sizes(self):
        for k in (2, 3, 13, 30):
            for s, r in product((1, k-1, k, k+1, 2*k), (0, 1)):
                n, zeros = k+3, k//2
                z = [0]*zeros+[1]*(n-zeros)
                start, first, second = witness(z, k, zeros, r, s)
                for i in first:
                    start = self.literal_strike(z, r, s, start, i)
                if s < k:
                    self.assertTrue(second)
                    pivot = start
                    for i in second:
                        start = self.literal_strike(z, r, s, start, i)
                    self.assertEqual(pivot, start)
                else:
                    self.assertEqual(start, second)
                    self.assertEqual(len(first), n+2*s+5)

    @staticmethod
    def literal_strike(z, r, threshold, state, label):
        n = len(z)
        ctrl, x = divmod(state, 2**(n+4))
        guess, count = divmod(ctrl, threshold)
        g, b = divmod(label, n)
        pos = n+2*(x >> b & 1)+g
        desired = z[b] ^ (g*r)
        if desired == x >> pos & 1:
            raise ValueError("not an error trace")
        cell = pos
        if (desired ^ (g*guess)) != x >> b & 1:
            count += g
            if count == threshold:
                guess, count = 1-guess, 0
            else:
                cell = b
        return ((guess*threshold+count) << (n+4))+(x ^ (1 << cell))

    def test_extension_grid(self):
        self.assertEqual(len(self.data["threshold"]["direct"]), 240)
        for k, _, _, threshold, _, cost in self.data["threshold"]["direct"]:
            self.assertEqual(cost, None if threshold < k else k+2*threshold+6)
        for row in self.data["representatives"]:
            k, s = row["k"], row["threshold"]
            self.assertEqual(row["maximum"], None if s < k else 3*k+5)

    def test_reject_zero_and_out_of_range_digits(self):
        for f, a in ((0, 0), (256, 1), (1, 8**8)):
            with self.assertRaises(ValueError):
                digits(f, a)
