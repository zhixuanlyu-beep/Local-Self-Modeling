"""Force physical errors on supplied rules, not only on optimized candidates."""
from copy import deepcopy
from pathlib import Path
from random import Random
import unittest

from local_self_modeling import anonymous_proof_search as search
from local_self_modeling.anonymous_prover import side_table, synthesize
from local_self_modeling.validation import read_validation
from scripts import audit_anonymous_prover as audit


class ProverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proofs = read_validation(search.CERTIFICATES)
        file = Path(__file__).resolve().parents[1]/"results/anonymous-proof-search.json.gz"
        cls.records = read_validation(file)["result"]["records"]

    def test_physical_challenge(self):
        rng = Random(4872)
        for n in [*range(2, 13), 61]:
            for k in range(2, n+1 if n <= 7 else 6):
                for states in (1, 2, 7, 21):
                    rule = [rng.randrange(4*states) for _ in range(4*states)]
                    result = search.instance(rule, n, k, rng.randrange(states), self.proofs)
                    x = result["local"].copy()
                    q, z, r = result["initial"], result["z"], result["r"]
                    self.assertEqual((len(x), len(z), set(z[:k])), (n, n, {0, 1}))
                    self.assertEqual(len(result["word"]), min(n+2*k, (5*n-1)//2))
                    last = None
                    for i, g in result["word"]:
                        self.assertTrue(0 <= i < n and (not g or i < k))
                        if last is not None:
                            self.assertEqual(x[i], last)
                        digit = rule[q*4+2*x[i]+g]
                        self.assertNotEqual(digit & 1, z[i] ^ (g*r))
                        q, x[i] = digit//4, (digit >> 1) & 1
                        last = x[i]
                    self.assertEqual(result["final"], [q, x])

    def test_certificate_reconstruction(self):
        proof = synthesize(3, 2, 6, budget=500, follow=True)
        self.assertEqual(proof, self.proofs[0])
        self.assertEqual(audit.replay(proof, follow=True)["indexed"], 64)

    def test_conditional_symmetries(self):
        for orientation in (False, True):
            table = side_table(4, 3, orientation)
            self.assertEqual(table[0], [0]*21)
            for i, row in enumerate(table):
                for op in range(4):
                    self.assertEqual(table[row[16+op]][16+op], i)
                    self.assertEqual(table[row[16+op]][20], row[20])
            self.assertEqual(table[1][16:20], [1]*4)

    def test_inconclusive_and_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "node limit"):
            synthesize(3, 2, 6, budget=1, follow=True)
        for n, k in [(1, 1), (4, 1), (7, 8), (8, 6)]:
            with self.assertRaises(ValueError):
                search.instance([0]*4, n, k, proofs=self.proofs)
        for rule in ([], [1], [2, 2, -1, 0], [1, 4, 0, 0]):
            with self.assertRaises(ValueError):
                search.instance(rule, 3, 2, proofs=self.proofs)

    def test_bad_predecessor_read_and_false_witness(self):
        bad = deepcopy(self.proofs[0])
        child = next(c for c in bad["nodes"][-1][1:] if c)
        bad["nodes"][child-1][0] ^= 2
        with self.assertRaises(ValueError):
            search.follows(bad)
        with self.assertRaises(ValueError):
            audit.replay(bad, follow=True)
        wrong = deepcopy(self.records[-1])
        wrong["example"]["skipped"] += 1
        with self.assertRaisesRegex(ValueError, "skip"):
            audit.check_example(self.proofs[-1], wrong)

    def test_examples_are_sharp(self):
        self.assertEqual(sum(p["root"] for p in self.proofs), 336360)
        for record, proof in zip(self.records, self.proofs, strict=True):
            audit.check_example(proof, record)
            self.assertEqual(search.challenge(record["rule"], proof), record["example"])
