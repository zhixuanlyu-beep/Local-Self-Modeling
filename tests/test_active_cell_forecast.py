from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling import active_cell_forecast as engine, active_cell_forecast_reference as audit
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ForecastTests(TestCase):
    def test_locked_from_blank(self):
        witness = engine.obstruction()
        self.assertEqual(witness, audit.witness())
        self.assertEqual(witness["path"], [[108,0,0],[36,42645,4],[17,42645,14]])
        self.assertEqual(len(witness["neighbors"]), 116)
        self.assertNotIn(65535, witness["neighbors"])

    def test_functions_and_cohort(self):
        report = read_validation(ROOT/"results/active-cell-forecast.json.gz")
        self.assertEqual(report["census"], [audit.classify(i) for i in range(16)])
        for name, code in (("prefix",8), ("exact",10)):
            self.assertEqual([r["code"] for r in report["census"] if r[name]==65536], [code])
        for g in report["groups"]:
            for r in g["runs"]:
                for e in r["epochs"]:
                    self.assertEqual(sum(e["rejected"]), e["vetoes"])
                    self.assertLessEqual(sum(e["codes"]),e["proposals"])
                    if g["rule"]=="locked":
                        self.assertEqual(e["clears"],0)
        report["locked"]["neighbors"].pop()
        with self.assertRaises(EvidenceError):
            audit.verify(report)

    def test_recovery(self):
        with TemporaryDirectory() as left, TemporaryDirectory() as right:
            a = engine.compile_walk(left, "active_paired.cpp")
            b = audit.compile_walk(right, "active_paired_reference.cpp")
            for arm in range(5,9):
                args = 5,arm,12,131072 if arm==7 else 1024
                row = engine.simulate((a,*args))
                self.assertEqual(row, audit.replay((b,*args)))
                if arm==7:
                    self.assertEqual([x["idle"] for x in row["epochs"]], [112306,66])
