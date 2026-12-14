"""Architecture-independent checks for the frozen multicell likelihoods."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod, ulp
from struct import pack
import unittest

from local_self_modeling.external_float import vote_power


# Raw calibration strengths before rounding for JSON, in negative/neutral/positive order.
STRENGTHS = (
    ("0x1.655c426fd706dp-2", "0x1.6776731654500p-2", "0x1.6999ef17c152dp-2"),
    ("0x1.5c51daae9209bp-3", "0x1.62dd40786b8b8p-3", "0x1.6964d1b10e46fp-3"),
)


class VotePowerTests(unittest.TestCase):
    def test_two_registered_tables(self):
        # Independent reference: NumPy 2.3.5 vector powers on the original
        # AVX-512 host, 2 plants x 7 counts x 6 signed probabilities.
        digest = sha256()
        for strengths in STRENGTHS:
            for n in range(7):
                for d in map(float.fromhex, strengths):
                    for sign in (1, -1):
                        p = (1 + sign * d) / 2
                        value = vote_power(p, n)
                        digest.update(pack("<d", value))
                        self.assertLessEqual(abs(Fraction(value) - Fraction(p)**n),
                                             Fraction(17, 32) * Fraction(ulp(value)))
        self.assertEqual(digest.hexdigest(), "ebb43ec2fff9ed923b674a9dda57086b659f24ecb2321676632164feb98dfa1f")

    def test_last_probe_is_an_exact_tie(self):
        # Uniform initial prior, four-tank horizon 6. Independently propagate
        # the five votes at the affected decision node as exact fractions.
        strengths = [Fraction(float.fromhex(x)) for x in STRENGTHS[1]]
        counts = (0, 0, 1, 0, 3, 1)
        masses = []
        for world in product((1, -1), repeat=3):
            p = [(1 + theta * d * sign) / 2 for theta, d in zip(world, strengths, strict=True)
                 for sign in (1, -1)]
            mass = prod(q**n for q, n in zip(p, counts, strict=True)) / 8
            masses.append((sum(world) > 0, mass, p))

        risks = []
        for action in range(3):
            risk = Fraction(0)
            for outcome in (2 * action, 2 * action + 1):
                positive = sum(mass * p[outcome] for sign, mass, p in masses if sign)
                negative = sum(mass * p[outcome] for sign, mass, p in masses if not sign)
                self.assertGreater(positive, negative)
                risk += min(positive, negative)
            risks.append(risk)
        self.assertEqual(len(set(risks)), 1)
