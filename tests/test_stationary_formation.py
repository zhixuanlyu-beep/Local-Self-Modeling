"""Check witnesses with explicit old-address reads and list writes."""
from collections import Counter
from itertools import product
from pathlib import Path
import unittest

from local_self_modeling import stationary_tables as tables
from local_self_modeling.stationary_extensions import finite_graph, block_cost
from local_self_modeling.stationary_native import literal_trace
from local_self_modeling.validation import read_validation


def unpack(state):
    return [state // 2**j % 2 for j in range(8)]


def transition(bits, effect, b, g, rule):
    m = bits[b]
    pos = 4 + 2*m + g
    a = bits[pos]
    if a != effect[b] ^ g:
        edit = rule // 4**(4*g+2*m+a) % 4
        bits[b] ^= edit % 2
        bits[pos] ^= edit // 2


def passed(bits, effect):
    return all(bits[4+2*bits[b]+g] == (effect[b] ^ g)
               for b, g in product(range(4), range(2)))


class StationaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "results/stationary-formation.json.gz"
        cls.result = read_validation(path)["result"]

    def test_ordinary_and_simultaneous_edits(self):
        self.assertEqual(tables.PROPOSED, 43625)
        for s, b, g, bit in product(range(256), range(4), range(2), range(2)):
            for rule in (43625, 65535, 0, 257*137):
                bits = unpack(s)
                transition(bits, [bit]*4, b, g, rule)
                self.assertEqual(unpack(tables.step(s, [bit]*4, (b, g), rule)), bits)

    def test_all_rule_intersections(self):
        rules = self.result["rules"]
        self.assertEqual([row["effect"] for row in rules["panels"]], list(map(list, tables.COVERED)))
        for name, counts, anonymous in (("reachable", [11600, 1172], [30, 6]),
                                        ("iid", [8248, 1172], [8, 6]),
                                        ("fair", [7360, 676], [0, 0])):
            self.assertEqual(rules["counts"][name], counts)
            self.assertEqual(rules["anonymous"][name], anonymous)
            for j in (0, 1):
                mask = tables.ALL
                for row in rules["panels"]:
                    mask &= int.from_bytes(bytes.fromhex(row["mask"][name][j]), "little")
                self.assertEqual(mask.to_bytes(8192, "little").hex(), rules["common"][name][j])
                self.assertEqual(mask.bit_count(), counts[j])
                self.assertEqual(sum(mask >> (257*k) & 1 for k in range(256)), anonymous[j])
                self.assertTrue(mask >> tables.PROPOSED & 1)

    def test_universal_fair_obstruction_independent_replay(self):
        data = self.result["followup"]["periodic"]
        self.assertEqual(data["search"], [[6, 720, 2], [7, 1431, 0]])
        self.assertEqual(data["period"], [0, 3, 4, 5, 1, 2, 4])
        self.assertEqual(set(data["period"]), set(range(6)))
        self.assertEqual(len(data["cycles"]), 256)
        for idx, (prefix, length, expected) in enumerate(data["cycles"]):
            self.assertGreater(length, 0)
            bits = [0]*8
            for k in range(prefix + length):
                if k == prefix:
                    self.assertEqual(bits, unpack(expected))
                for i in data["period"]:
                    transition(bits, [0, 1, 1, 0], *tables.TRAIN[i], 257*idx)
                    self.assertFalse(passed(bits, [0, 1, 1, 0]))
            self.assertEqual(bits, unpack(expected))

    def test_success_is_absorbing_and_phase_free(self):
        for effect in tables.COVERED:
            for s in tables.STATES:
                if passed(unpack(s), effect):
                    for q in tables.TRIALS:
                        self.assertEqual(tables.step(s, effect, q, 65535), s)
            self.assertEqual(tables.block_witness(effect, [0])["bound"], 2)
        self.assertIsNone(tables.block_witness(tables.PARITY, [0], 0)["bound"])
        self.assertEqual(tables.block_witness(tables.PARITY, [102])["bound"], 0)

    def test_tight_block_certificates(self):
        self.assertEqual(len(self.result["blocks"]), 8)
        for case in self.result["blocks"]:
            effect = case["effect"]
            for key, bound in (("blank", 2), ("arbitrary", 5)):
                witness = case[key]
                self.assertEqual(witness["bound"], bound)
                bits = unpack(witness["initial"])
                if key == "blank":
                    self.assertFalse(any(bits))
                blocks = 0
                seen = set()
                for i in witness["incomplete"]:
                    seen.add(i)
                    transition(bits, effect, *tables.TRAIN[i], 43625)
                    if len(seen) == 6:
                        blocks += 1
                        seen.clear()
                self.assertEqual(blocks, bound-1)
                self.assertFalse(seen)
                self.assertFalse(passed(bits, effect))
                for b, g in tables.TRAIN:
                    transition(bits, effect, b, g, 43625)
                self.assertTrue(passed(bits, effect))

    def test_order_effect_and_controls(self):
        controls = self.result["controls"]
        self.assertEqual(len(controls), 16)
        for case in controls:
            counts = case["permutations"]["scores"]
            self.assertEqual(sum(counts.values()), 226800)
            if case["effect"][0] != case["effect"][1]:
                self.assertEqual(counts["8"], 207900)
        self.assertEqual(controls[6]["fixed"], dict(blank_six=6, repeat=4, phase=8,
                                                   stationary=8, direct=7, installed=8))
        self.assertEqual(controls[12]["fixed"]["stationary"], 6)

    def test_generalization_and_counterexamples(self):
        follow = self.result["followup"]
        self.assertEqual(Counter((z, a) for _, z, a in follow["general"]), {(2, 4): 24, (2, 5): 72})
        neg = follow["counterexamples"]
        self.assertEqual(len(set(map(tuple, neg["third_row"]))), 3)
        edges, count = finite_graph(neg["third_row"])
        self.assertIsNone(block_cost(edges, count, True))
        self.assertEqual(*neg["observed"])
        self.assertNotEqual(*neg["hidden"])

    def test_native_training_and_deployment(self):
        for name, run in self.result["native"].items():
            trace, deployments = literal_trace(run["initial"], run["order"])
            self.assertEqual(trace, run["trace"])
            self.assertEqual(deployments, run["deployments"])
            self.assertTrue(all(row[21] == sum(row[22:]) for row in trace))
            scores = [sum(row[-1] == g for row, (_, g) in zip(deployments[i::4], tables.TRIALS))
                      for i in range(4)]
            self.assertEqual(scores, [6, 2, 6, 2] if name == "mixed" else [8, 0, 8, 0])
