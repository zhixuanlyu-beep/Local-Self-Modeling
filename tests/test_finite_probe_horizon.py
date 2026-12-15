import json
import unittest
from fractions import Fraction as F
from pathlib import Path

from scripts.finite_probe_horizon import audit, boundary, common_interval


class FiniteProbeHorizonTests(unittest.TestCase):
    def test_archived_audit(self):
        archived = Path(__file__).resolve().parents[1] / "results/finite-probe-horizon.json"
        self.assertEqual(audit(), json.loads(archived.read_text()))

    def test_closed_bands_at_threshold(self):
        for h in (1, 3, 12):
            word = (F(1, 2),) * h
            e = boundary(h)
            lo, hi = common_interval(word, e)
            self.assertEqual(lo, hi)
            self.assertIsNone(common_interval(word, e - F(1, 10**6)))
