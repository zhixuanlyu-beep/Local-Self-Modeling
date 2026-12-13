from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling.active_cell_erosion import (
    ROOT, assemble, certificate, compile_walk, lock, read_validation, replay, simulate,
)
from local_self_modeling.evidence import EvidenceError


class ErosionTests(TestCase):
    def test_gate_rank_and_counterexample(self):
        counts = certificate(False)
        self.assertEqual(counts,certificate(True))
        self.assertEqual(len(counts),512)
        self.assertEqual(sum(65536-sum(n for _,n in c) for c in counts),108)
        self.assertEqual(lock(False),lock(True))
        self.assertEqual(len(lock(True)["masks"]),116)
        self.assertLess(max(lock(True)["masks"]),65535)

    def test_failures_and_balance(self):
        report = read_validation(ROOT/"results/active-cell-erosion.json.gz")
        self.assertEqual(report,assemble(report["groups"],True))
        self.assertEqual([[r["seed"] for r in g["runs"] if all(e["idle"] for e in r["epochs"])]
                          for g in report["groups"]],[[],[28],[21],[],[265],[271]])
        report["groups"][2]["runs"][1]["epochs"][0]["updates"][3] = 1
        with self.assertRaises(EvidenceError):
            assemble(report["groups"],True)

    def test_paired_generators(self):
        with TemporaryDirectory() as f, TemporaryDirectory() as g:
            main = compile_walk(f,"active_paired.cpp")
            other = compile_walk(g,"active_paired_reference.cpp")
            for n in (5,8):
                for arm in (11,17,18,19):
                    job = (n,arm,28,2048)
                    x,y = bytearray(),bytearray()
                    self.assertEqual(simulate((main,*job),stream=x),replay((other,*job),stream=y))
                    self.assertEqual(x,y)
