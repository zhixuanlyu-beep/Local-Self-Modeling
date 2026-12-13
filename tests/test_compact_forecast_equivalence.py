from unittest import TestCase

from local_self_modeling.compact_forecast_equivalence import Predictor, audit_graph, verify
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ForecastEquivalenceTests(TestCase):
    def test_all_assignments(self):
        report = read_validation(ROOT/"results/compact-forecast-equivalence.json.gz")
        self.assertEqual(verify(report),2**49)
        report["outputs"][0]["wrong"] = 1
        with self.assertRaises(EvidenceError):
            verify(report)

    def test_wrong_veto_erosion_and_early_read(self):
        circuit, outputs = Predictor.graph()
        outputs["veto"] = 0
        outputs["after.0"] = "level.0"
        outputs["predicted.0"] = "trial.0"
        result = {r["name"]:r for r in audit_graph(circuit,outputs)["outputs"]}
        for name in ("veto","after.0","predicted.0"):
            self.assertGreater(result[name]["wrong"],0)
            self.assertEqual(len(result[name]["witness"]),49)
        self.assertEqual(result["predicted.0"]["premature"], ["trial.0"])
