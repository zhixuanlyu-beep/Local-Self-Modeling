from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling import active_cell_compact as engine, active_cell_compact_check as follow
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class CompactTests(TestCase):
    def test_edges_and_trials(self):
        report = read_validation(ROOT/"results/active-cell-compact.json.gz")
        with TemporaryDirectory() as left, TemporaryDirectory() as right:
            a = engine.compile_walk(left,"active_paired.cpp")
            b = engine.compile_walk(right,"active_paired_reference.cpp")
            for binary,audit in ((a,False),(b,True)):
                profiles,digest = engine.inspect(binary,report["plan"]["arms"],audit)
                self.assertEqual(profiles,report["profiles"])
                self.assertEqual(digest,report["rates_sha256"])
            self.assertEqual(profiles[5]["down"],[4096,5588310])
            for policy in range(11,17):
                args = 5,policy,15,131072 if policy==11 else 1024
                row = engine.simulate((a,*args))
                self.assertEqual(row,engine.replay((b,*args)))
                if policy==11:
                    self.assertEqual([e["idle"] for e in row["epochs"]],[123549,37])
        report["groups"][0]["runs"][0]["epochs"][0]["updates"][1] += 1
        with self.assertRaises(EvidenceError):
            engine.verify(report)

    def test_followup_cohort(self):
        report = read_validation(ROOT/"results/active-cell-compact-check.json.gz")
        self.assertEqual(follow.summarize(report["groups"]),report["paired"])
        self.assertEqual([list(map(len,row)) for row in report["paired"]],
                         [[64,0,0,0],[64,0,0,0],[54,5,4,1],[59,0,1,4]])
        report["groups"].pop()
        with self.assertRaises(EvidenceError):
            follow.verify(report)
