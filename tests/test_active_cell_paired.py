from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling.active_cell_paired import compile_walk, simulate
from local_self_modeling.active_cell_paired_reference import replay, verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class PairedTests(TestCase):
    def test_replay_and_recovery(self):
        with TemporaryDirectory() as left, TemporaryDirectory() as right:
            binary = compile_walk(left, "active_paired.cpp")
            reference = compile_walk(right, "active_paired_reference.cpp")
            for n in (5,8):
                for arm in range(5):
                    args = n,arm,1 if arm==4 else 16,131072 if n==8 and arm in (1,4) else 4096
                    result = simulate((binary,*args))
                    self.assertEqual(result, replay((reference,*args)))
                    if args[-1]==131072:
                        expected = [86178,63745] if arm==1 else [52522,4088]
                        self.assertEqual([e["idle"] for e in result["epochs"]], expected)
                    for e in result["epochs"]:
                        self.assertLessEqual(e["successes"]+e["timeouts"], 32*args[-1])
                        self.assertLessEqual(e["bypasses"]+e["vetoes"], e["proposals"])

    def test_matched_failures(self):
        report = read_validation(ROOT/"results/active-cell-paired.json.gz")
        hits = [[sum(bool(run["epochs"][i]["idle"]) for run in g["runs"]) for i in range(2)]
                for g in report["groups"]]
        self.assertEqual(hits, [[0,0],[0,1],[0,1],[0,0],[4,9],[2,5]])
        report["groups"].pop(0)
        with self.assertRaises(EvidenceError):
            verify(report)
