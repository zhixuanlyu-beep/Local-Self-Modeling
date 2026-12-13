from subprocess import CalledProcessError, check_output
from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.permission_origin import (
    RULES, SEEDS, certificate, compile_walk, experiment, simulate,
)
from local_self_modeling.permission_routing import classify, obstruction, paths, source


class PermissionTests(TestCase):
    def test_support_partition_and_missing_paths(self):
        data = source("permission-routing")
        self.assertEqual(classify(True),classify(False))
        self.assertEqual(data["partition"],classify(True))
        self.assertEqual(data["partition"]["counts"],[23625,12600,6720,3584,4096])
        self.assertEqual(data["partition"]["deterministic"],[192,48,12,3,1])
        self.assertEqual([f["states"] for f in data["failures"]],[1,1776,63,1])
        for failure in data["failures"]:
            self.assertEqual(failure["accepted"]+failure["blocked"],116*failure["states"])
            self.assertNotIn(failure["address"],failure["events"][-1][-1])
        # One write does not yet weaken the prediction at address 2.
        with self.assertRaises(EvidenceError):
            obstruction(3,paths()[3][:-1],False)

    def test_closed_loop_and_fixed_history(self):
        data = source("permission-origin")
        self.assertEqual(data["certificate"],certificate())
        self.assertEqual(len(data["groups"]),8)
        expected = (73,96,4,0,77,96,7,0)
        for i,g in enumerate(data["groups"]):
            self.assertEqual([r["seed"] for r in g["runs"]],list(SEEDS))
            self.assertEqual(g["rule"],RULES[i%4])
            self.assertEqual(sum(all(r["epochs"][1]["bindings"]) for r in g["runs"]),expected[i])
            for row in g["runs"]:
                old = [None]*4
                for epoch in row["epochs"]:
                    self.assertEqual(sum(epoch["eroded"]),epoch["clears"])
                    for k,event in enumerate(epoch["bindings"]):
                        if old[k]:
                            self.assertEqual(old[k],event)
                        if epoch["eroded"][k]:
                            self.assertIsNotNone(event)
                    old = epoch["bindings"]
                    if g["rule"]=="direct":
                        fixed = epoch["fixed_history"]
                        self.assertEqual(fixed["direct"],old)
                        self.assertEqual(fixed["shifted"],old[-1:]+old[:-1])
                if g["rule"]=="direct":
                    self.assertTrue(all(fixed["blind"]))
                    self.assertTrue(all(old[1:]))

    def test_trace_rejects_altered_write_and_early_clear(self):
        with TemporaryDirectory() as f, TemporaryDirectory() as g, TemporaryDirectory() as h:
            a = compile_walk(f,"active_paired.cpp")
            b = compile_walk(g,"active_paired_reference.cpp")
            reader = compile_walk(h,"permission_audit.cpp")
            for arm in range(25,29):
                job = (5,arm,3,4096,None)
                self.assertEqual(experiment((a,reader,False,*job)),experiment((b,reader,True,*job)))
            raw = bytearray()
            simulate((a,5,25,3,4096),stream=raw)
            pos = next(k for k in range(0,len(raw),19) if raw[k+18]!=255)
            address = raw[pos+18]//16
            self.assertEqual(raw[pos+8+2*address],1)
            for offset in (5,8+2*address,16,18):
                changed = raw.copy()
                changed[pos+offset] ^= 1
                with self.assertRaises(CalledProcessError):
                    check_output([reader,"5","25","3","4096"],input=changed)
