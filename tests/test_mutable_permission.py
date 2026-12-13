from subprocess import CalledProcessError, check_output
from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling.mutable_permission import ARMS, SEEDS, compile_walk, execute, simulate, theory
from local_self_modeling.route_transfer import classify, intervene, source


class MutableTests(TestCase):
    def test_exact_progress(self):
        data = source("mutable-permission")
        self.assertEqual(theory(False),theory(True))
        self.assertEqual(data["theory"],theory(True))
        for row in data["theory"]["predicates"]:
            self.assertEqual(sum(row["histogram"])+row["unreachable"],256)
            self.assertEqual(row["unreachable"]==0,bool(row["code"]&2))
        for g in data["groups"]:
            self.assertEqual([r["seed"] for r in g["runs"]],list(SEEDS))
            for run in g["runs"]:
                for e in run["epochs"]:
                    self.assertLessEqual(e["changes"],e["attempts"])
                    self.assertEqual(bool(e["first_identity"]),bool(e["identity_pairs"]))
                    if g["rule"]=="fixed-zero":
                        self.assertEqual(e["route"],0)
                    if g["rule"]=="fixed-identity":
                        self.assertEqual(e["route"],228)
                        self.assertEqual(e["identity_pairs"],131072)

    def test_transfer_and_suppression(self):
        report = source("route-transfer")
        self.assertEqual(report["counts"]["guarantee"],625)
        self.assertEqual(report["counts"]["unknown"],150)
        self.assertEqual(sum(report["counts"].values()),4096)
        for mask,row in enumerate(report["matrix"]):
            self.assertEqual(row,[classify(i,mask,True) for i in range(256)])
        for example in report["interventions"]:
            k = example["predicate"]
            for label in ("suppressed","actual"):
                run = example[label]
                self.assertEqual(run,intervene(k,label=="suppressed",True))
                self.assertEqual(run["events"][-1]["mask"],149 if label=="actual" and k&2 else 0)

    def test_replay_and_reject_tampering(self):
        with TemporaryDirectory() as f, TemporaryDirectory() as g, TemporaryDirectory() as h:
            main = compile_walk(f,"active_paired.cpp")
            other = compile_walk(g,"active_paired_reference.cpp")
            reader = compile_walk(h,"permission_audit.cpp")
            for n in (5,8):
                for arm in range(32,32+len(ARMS)):
                    job = n,arm,7,1024
                    self.assertEqual(execute((main,reader,False,*job)),execute((other,reader,True,*job)))
            raw = bytearray()
            simulate((main,5,36,7,1024),stream=raw)
            start = next(i for i in range(0,len(raw),20) if 124<=raw[i+4]<132)
            self.assertEqual(raw[start+5],0)
            for index in (4,5,6,7,19):
                changed = raw.copy()
                changed[start+index] ^= 1
                with self.assertRaises(CalledProcessError):
                    check_output([reader,"5","36","7","1024"],input=changed)

    def test_bypass_failures_retained(self):
        report = source("route-transfer-bypass")
        for group in report["groups"]:
            self.assertEqual(len(group["runs"]),256)
            self.assertEqual(group["shortest"],[])
        for entry in report["exits"]:
            self.assertEqual([v["count"] for v in entry["levels"]],[0,0,0])
