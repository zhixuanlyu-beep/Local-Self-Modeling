from itertools import product
from random import Random
from unittest import TestCase
from unittest.mock import Mock

from local_self_modeling import hold_competition as engine, hold_competition_reference as audit
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


def swap(gate):
    return ((gate & 5)<<1) | ((gate & 10)>>1)


class HoldCompetitionTests(TestCase):
    def test_conjugacy(self):
        for g, h, x, bit in product(range(16), range(2), range(2), range(22)):
            first = Mock()
            first.randrange.return_value = bit
            second = Mock()
            second.randrange.return_value = bit if bit<18 else bit^1
            w, u, e = engine.update(g<<18, h, x, True, first)
            v, t, d = engine.update(swap(g)<<18, h, 1-x, True, second)
            self.assertEqual((v>>18, t), (swap(w>>18), u))
            self.assertEqual(v%engine.N, w%engine.N)
            self.assertEqual(d, e^1 if 18<=e<=23 else e)

    def test_reference_and_held_release(self):
        for body, p, a in product(product(range(2), repeat=2), range(2), range(2)):
            for inverse in (0, 1):
                self.assertEqual(engine.reference(p+16*a, body, inverse), 1-inverse)
        for gate in (8, 9, 10, 11):
            self.assertEqual(engine.update(gate<<18, 1, 0, True, Random(0))[1], 0)

    def test_controls(self):
        report = read_validation(ROOT / "results/hold-competition.json.gz")
        good, missing = engine.outcomes()
        masks = set(good) | {65535 ^ a ^ b for a,b in zip(good, missing)}
        for arm, incorrect in zip(report["arms"], (0, 148704, 148704, 1048416), strict=True):
            self.assertEqual(sum(r["incorrect"] for r in arm["census"]), incorrect)
            name = arm["name"]
            valid = {m:engine.stationary(m, name) for m in masks}
            self.assertEqual(engine.run(0, name, good, missing, valid), arm["runs"][0])
        self.assertEqual(sum(all(e["absorption"]=="correct" for e in r["epochs"])
                             for r in report["arms"][0]["runs"]), 12)
        report["arms"].pop()
        with self.assertRaises(EvidenceError):
            audit.verify(report)
