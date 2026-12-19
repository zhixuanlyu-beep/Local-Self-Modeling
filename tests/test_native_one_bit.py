"""Native record and checkpoint tests without requiring an upstream checkout."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling import native_flag_enumeration as engine
from local_self_modeling import native_one_bit as native
from local_self_modeling import one_bit_repair as abstract
from local_self_modeling.validation import canonical_json, read_validation, write_validation
from scripts import audit_native_one_bit as independent


class NativeOneBitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = read_validation(engine.ROOT/"results/native-one-bit.json.gz")["result"]

    def test_complete_domain_and_decoupled_mechanisms(self):
        records = self.saved["rows"]
        self.assertEqual(len(records), 16384)
        self.assertEqual(sha256(canonical_json(records)).hexdigest(), self.saved["row_digest"])
        self.assertEqual(len(native.index_rows(records)), len(engine.DOMAIN))
        rule = abstract.digits(*abstract.WINNER)
        for args, (key, row, steps) in zip(engine.DOMAIN, records, strict=True):
            self.assertEqual(list(args), key)
            self.assertEqual(steps, native.LENGTHS)
            self.assertEqual(row, independent.expected(*key))
            s, b, g, z, r = key
            self.assertEqual(abstract.error_step(s, 4, b, g, z ^ (g*r), rule),
                             native.destination(row, "native"))

    def test_both_orders_sample_every_context(self):
        contexts = set()
        cases = list(native.sample_inputs())
        for key in cases:
            row = engine.expected(*key)
            contexts.add(tuple(row[i] for i in (8, 11, 12, 13, 23)))
        self.assertEqual(len(cases), 32)
        self.assertEqual(contexts, set(product(range(2), repeat=5)))
        self.assertEqual({k[1] for k in cases}, set(range(4)))

    def test_maximum_and_negative_controls(self):
        for case in self.saved["recovery"]:
            expected = 20+9*sum(case["z"][2:])
            self.assertEqual(case["native"]["maximum"], expected)
            self.assertEqual(len(case["terminal"]), 4)
            self.assertEqual(max(case["coverage"]), 13 if expected > 20 else 9)
            for arm, period in (("clamp", 2), ("new_address", 4)):
                self.assertIsNone(case[arm]["maximum"])
                self.assertEqual(len(case[arm]["cycle"]), period)
        with self.assertRaises(ValueError):
            native.destination(self.saved["rows"][0][1], "edited")

    def test_persistent_and_counterfactual(self):
        table = {tuple(key): row for key, row, _ in self.saved["rows"]}
        independent.persistent(self.saved, table)
        altered = dict(self.saved, intervention=deepcopy(self.saved["intervention"]))
        altered["intervention"]["traces"][1][1][13] ^= 1
        with self.assertRaises(ValueError):
            independent.persistent(altered, table)

    def test_checkpoint_rejects_mixed_source_and_rehashed_wrong_outputs(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = deepcopy(self.saved["rows"][:engine.SHARD])
            params = dict(upstream=None, revision="rev", last=True, digest="sig", folder=folder)

            def save(digest):
                write_validation(folder/"00000.json.gz",
                                 dict(identity=[digest, "rev", True, 0], rows=rows,
                                      sha256=sha256(canonical_json(rows)).hexdigest()))

            save("old")
            with self.assertRaises(EvidenceError):
                engine.shard(0, **params)
            save("sig")
            self.assertEqual(engine.shard(0, **params), rows)
            rows[-1][1][19] ^= 1
            save("sig")
            with self.assertRaises(EvidenceError):
                engine.shard(0, **params)

    def test_bad_length_and_missing_records(self):
        corrupt = deepcopy(self.saved["rows"][0])
        corrupt[-1][0] += 1
        with self.assertRaises(EvidenceError):
            native.index_rows([corrupt])
        with self.assertRaises(ValueError):
            native.index_rows(self.saved["rows"][:32])
