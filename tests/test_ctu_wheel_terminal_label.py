from pathlib import Path
import runpy
import tempfile
import unittest


sut = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/ctu_wheel_terminal_label.py"))


def traces(level, n=256):
    return [tuple(level + i/1024 for _ in range(6)) for i in range(n)]


class CTUWheelTerminalTests(unittest.TestCase):
    def test_perfect_detector_and_explicit_ineligible_abstention(self):
        train = [(False, traces(-2)), (True, traces(2))] * 6
        test = [(False, traces(-1)), (True, traces(1))] * 5 + [(True, traces(1, 63))]
        for variant in ("ordered", "permuted"):
            report = sut["compare"](train, test, mode=variant, n=64)
            self.assertTrue(report["sufficient_class_support"])
            self.assertEqual(report["test_eligible"], [5, 5])
            self.assertEqual(report["matrix"]["success"], {"success": 5, "failure": 0, "abstain": 1})
            self.assertEqual(report["false_confirmation_rate"], 0)
            self.assertEqual(report["success_confirmation_rate"], 5/6)

    def test_single_class_input_preserves_decision_gate(self):
        train = [(True, traces(2))] * 10
        test = [(False, traces(-1)), (True, traces(1))] * 5
        report = sut["compare"](train, test, mode="ordered", n=128)
        self.assertFalse(report["sufficient_class_support"])
        self.assertEqual([row["abstain"] for row in report["matrix"].values()], [5, 5])

    def test_rejects_unverified_data(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.csv"
            path.write_text("unverified data")
            with self.assertRaisesRegex(ValueError, "MD5"):
                sut["read_trials"](path)
