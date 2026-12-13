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


class ForecastControlTests(TestCase):
    def test_common_prefix(self):
        from struct import pack
        from local_self_modeling.active_cell_forecast_control import divergence, audit_split
        def record(mask,old=1):
            return pack("<HHBBBB8xH",old,1,2,int(mask==1),0,0,mask)
        for split in (divergence,audit_split):
            self.assertIsNone(split(record(1),record(1)))
            self.assertEqual(split(record(1)*2,record(1)+record(3))["pair"],2)
            with self.assertRaises(EvidenceError):
                split(record(1),record(3,old=2))

    def test_fixed_and_adaptive(self):
        report = read_validation(ROOT/"results/active-cell-forecast-control.json.gz")
        for row in report["rows"]:
            for e in row["fixed"]:
                self.assertEqual(e["strengths"],[0,4096,0,4096])
                self.assertEqual(e["accepted_loss"]+e["false_veto"],0)
                self.assertEqual(e["codes"][10],sum(e["codes"]))
        self.assertEqual(report["rows"][12]["cold_split"]["kept"], [1,0])


class ForecastCarryTests(TestCase):
    def test_recovery_factors(self):
        from local_self_modeling.active_cell_forecast_carry import verify
        report = read_validation(ROOT/"results/active-cell-forecast-carry.json.gz")
        rows = report["rows"]
        self.assertEqual([sum(bool(r["resets"][i]["idle"]) for r in rows) for i in range(8)],
                         [7,1,7,1,0,0,0,0])
        self.assertEqual([e["idle"] for e in rows[0]["clamp"]], [None,None])
        self.assertEqual([r["seed"] for r in rows if r["resets"][0]["idle"]
                          and not r["clamp"][1]["idle"]], [12,6,7])
        rows.pop()
        with self.assertRaises(EvidenceError):
            verify(report)

    def test_single_decision(self):
        parent = read_validation(ROOT/"results/active-cell-forecast.json.gz")["groups"][2]["runs"][12]
        with TemporaryDirectory() as left, TemporaryDirectory() as right:
            a = engine.compile_walk(left, "active_paired.cpp")
            b = audit.compile_walk(right, "active_paired_reference.cpp")
            for intervention in ((64,), (0,74)):
                args = 5,7,12,131072,*intervention
                row = engine.simulate((a,*args))
                self.assertEqual(row, audit.replay((b,*args)))
                self.assertIsNone(row["epochs"][1]["idle"])
                if intervention==(64,):
                    self.assertEqual(row["epochs"][0],parent["epochs"][0])
                else:
                    self.assertIsNone(row["epochs"][0]["idle"])


class ForecastScaleTests(TestCase):
    def test_decision_alignment_and_hits(self):
        from local_self_modeling.active_cell_forecast_scale import first_split, verify
        report = read_validation(ROOT/"results/active-cell-forecast-scale.json.gz")
        arms = list(zip(*(r["conditions"] for r in report["rows"]), strict=True))
        self.assertEqual([sum(bool(c["epoch"]["idle"]) for c in arm) for arm in arms],
                         [7,0,5,3,8,2,1,3,3])
        self.assertEqual([sum(c["split"] is not None for c in arm) for arm in arms],
                         [0,11,7,11,11,11,11,11,11])
        baseline = bytearray(36)
        other = baseline.copy()
        other[8] = 1
        self.assertIsNone(first_split(baseline,other))
        other[23] = 1
        self.assertEqual(first_split(baseline,other),2)
        other[24] = 1
        with self.assertRaises(EvidenceError):
            first_split(baseline,other)
        report["rows"].pop()
        with self.assertRaises(EvidenceError):
            verify(report)
