from unittest import TestCase

from local_self_modeling.active_monotone_decoder import evidence, verify
from local_self_modeling.evidence import EvidenceError


class DecoderTests(TestCase):
    def test_coverage_and_timing(self):
        data = evidence()
        self.assertEqual(verify(data),384)
        rows = data["rows"]
        self.assertEqual(sum(bool(r["ordinary"]) for r in rows[:256]),144)
        self.assertEqual(sum(bool(r["circuit"]) for r in rows[:256]),240)
        self.assertEqual(sum(bool(r["delayed"]) for r in rows[256:]),64)
        rows[1]["circuit"][0][2] ^= 1
        with self.assertRaises(EvidenceError):
            verify(data)
