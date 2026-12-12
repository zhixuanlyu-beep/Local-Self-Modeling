from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.native_bounded import audit, charge, pooled_type, stream
from local_self_modeling.validation import read_validation


class NativeBoundedTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.report = read_validation(root / "results/native-bounded.json.gz")

    def test_orders_caps_and_intervention(self):
        audit(self.report)
        runs = self.report["runs"]
        for group in (runs[:4], runs[4:]):
            self.assertEqual({(r["capacity"], r["order"]) for r in group},
                             {(c, o) for c in (621, 1237) for o in ("first", "last")})
            for run in group:
                self.assertEqual(run["row"], group[0]["row"])
                self.assertEqual(run["steps"], 7032)
                self.assertEqual(run["peaks"][2], 1 if run["capacity"] == 621 else 2)
                self.assertEqual(len(run["admit"]), 12)
        self.assertEqual(runs[0]["row"][0], runs[4]["row"][0])
        self.assertEqual(runs[0]["model"][1], runs[4]["model"][1])
        self.assertNotEqual(runs[0]["row"][1][2], runs[4]["row"][1][2])
        self.assertEqual(runs[0]["row"][3], [4, 0, 0, 0])
        self.assertEqual(runs[0]["row"][4][1], 2)

    def test_reserve_goal_zero_as_well_as_one(self):
        class Fixture:
            nodes = range(100)

        self.assertEqual(charge(Fixture, [(0, 0), (1, 1)]), 114)
        self.assertEqual(charge(Fixture, [(0, None), (1, 0)]), 111)
        with self.assertRaisesRegex(ValueError, "insufficient capacity"):
            stream(None, None, (), 620, "first", None)

    def test_identifiers_recycled_only_after_reduction(self):
        class Fixture:
            def __init__(self):
                self.nodes = {}

            def cell(self, kind):
                name = f"c{self.next}"
                self.nodes[name] = kind
                return name

            def reduce(self, a, b):
                self.cell("e")
                self.cell("e")
                del self.nodes[a], self.nodes[b]

        net = pooled_type(Fixture, 2)()
        net.cell("g")
        net.cell("e")
        for _ in range(100):
            net.reduce(*net.nodes)
            self.assertEqual(len(net.nodes), 2)
            self.assertEqual(len(net.spare), 2)
        self.assertEqual(net.peak, 4)

    def test_growth_and_tampering(self):
        controls = self.report["controls"]
        self.assertEqual(controls["retained"][-1], 317)
        self.assertEqual(controls["delayed"][-1], 365)
        self.report["runs"][0]["physical_peak"] = 624
        with self.assertRaises(ValueError):
            audit(self.report)
        controls["erasure"][0][-1] -= 1
        with self.assertRaises(EvidenceError):
            audit(self.report)
