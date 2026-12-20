import io
import lzma
from hashlib import sha256
from itertools import product
from pathlib import Path
from shutil import which
from subprocess import run
from tempfile import TemporaryDirectory
import unittest

from local_self_modeling import anonymous_general_extension as general
from local_self_modeling.anonymous_capacity import strikes
from scripts import anonymous_refutations as proofs
from scripts import audit_anonymous_general as independent


class GeneralExtensionTests(unittest.TestCase):
    def test_all_worlds_and_embedded_cases(self):
        worlds = list(general.population_cases())
        self.assertEqual(worlds, list(independent.scenarios()))
        self.assertEqual(len(set(worlds)), 18)
        self.assertEqual(sum(sum(ns) == 4 for ns, r in worlds), 8)
        for ns, r in worlds:
            self.assertTrue(all(ns[i] for i in (0, 1)))
            self.assertLessEqual(sum(ns[:2]), 3)
            self.assertLessEqual(sum(ns[2:]), 1)

    def test_rule_constraints(self):
        for sign in (0, 1):
            rows = general.rows(5, sign)
            self.assertEqual(list(general.shared(rows)), list(independent.rule_constraints(sign, [])))
            self.assertEqual([len(row) for row in rows], [9]*8+[18]*12)
        with self.assertRaises(ValueError):
            general.generate(2)

    def test_symmetry_and_positive_assignment(self):
        worlds = [((1, 1, 0, 0), r) for r in (0, 1)]
        rule = strikes(2)
        s, normalized = general.normalize(rule)
        self.assertEqual(general.normalize(normalized), (s, normalized))
        self.assertEqual(general.positive(rule, worlds), normalized)
        with self.assertRaisesRegex(ValueError, "excluded"):
            general.positive(rule, worlds, [[]])
        for h, u in product((0, 1), repeat=2):
            changed = []
            for q, m, g in product(range(4), (0, 1), (0, 1)):
                code = rule[4*q+2*(m ^ h)+g]
                changed.append(code ^ (3*h) ^ (u*g))
            self.assertEqual(general.normalize(changed), (s, normalized))
        with self.assertRaisesRegex(ValueError, "decoder"):
            general.normalize([0]*20)
        with self.assertRaisesRegex(ValueError, "closed"):
            general.normalize([*rule, 1, 3, 2, 0])
        with self.assertRaisesRegex(ValueError, "forbidden"):
            general.assignment([0]*20, 0, worlds)

    def test_small_independent_controls(self):
        self.assertEqual(independent.small_orbits(),
                         [dict(sign=s, multiplicity=[[2, 46], [4, 586]]) for s in (0, 1)])
        self.assertEqual(independent.indexed(strikes(3), 4, 3), 10)
        with self.assertRaisesRegex(ValueError, "cycle"):
            independent.indexed([0]*4, 4, 3)

    def test_decode_shards_and_reject_corruption(self):
        raw = b"a\x02\0a\0"
        data = lzma.compress(raw)
        with TemporaryDirectory() as path:
            directory = Path(path)
            parts = []
            for i, piece in enumerate([data[:5], data[5:18], data[18:]]):
                name = f"test.{i}"
                (directory/name).write_bytes(piece)
                parts.append(dict(file=name, size=len(piece), sha256=sha256(piece).hexdigest()))
            spec = dict(parts=parts, size=len(raw), sha256=sha256(raw).hexdigest(),
                        xz_sha256=sha256(data).hexdigest())
            out = io.BytesIO()
            proofs.expand_archive(directory, spec, out)
            self.assertEqual(out.getvalue(), raw)
            for changed in (dict(parts=parts[:-1]), dict(size=len(raw)-1), dict(sha256="0"*64),
                            dict(xz_sha256="1"*64), dict(parts=parts+parts),
                            dict(parts=[dict(file="../unsafe")]), dict(parts=[dict(parts[0], size=9)])):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    proofs.expand_archive(directory, {**spec, **changed}, io.BytesIO())


@unittest.skipUnless(which("g++"), "requires a C++17 compiler")
class PropagationTests(unittest.TestCase):
    formula = b"p cnf 2 4\n1 2 0\n1 -2 0\n-1 2 0\n-1 -2 0\n"
    binary = b"a\x02\0a\0"

    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.exe = cls.root/"checker"
        proofs.compile_checker(cls.exe)

    def check(self, content, cnf=None, binary=True):
        source, proof = self.root/"test.cnf", self.root/"proof"
        source.write_bytes(self.formula if cnf is None else cnf)
        proof.write_bytes(content)
        flags = ["--binary"] if binary else []
        return run([str(self.exe), str(source), str(proof), *flags], capture_output=True)

    def test_required_steps(self):
        self.assertEqual(self.check(self.binary).stdout, b"VERIFIED 2 4 2 0\n")
        self.assertEqual(self.check(b"1 0\n0\nd 1 2 0\n", binary=False).stdout,
                         b"VERIFIED 2 4 2 1\n")
        for invalid in (b"", b"a\0", b"a\x02\0", b"a\x01\0a\0", b"e\0", b"a\x06\0a\0",
                        b"a\x80", b"a\x80\x80\x80\x80\x80\x80", self.binary+b"a\0",
                        self.binary+b"d", b"d\x02\0a\0"):
            with self.subTest(invalid=invalid):
                self.assertNotEqual(self.check(invalid).returncode, 0)
        for bad in (self.formula[:-3], self.formula+b"0\n", self.formula.replace(b"-2", b"-2x"),
                    self.formula.replace(b" 4\n", b" 3\n"), self.formula.replace(b"-2", b"-3")):
            self.assertNotEqual(self.check(self.binary, bad).returncode, 0)

    def test_long_watches_and_deletions(self):
        clauses = [[s, 2*t, 3*u] for s, t, u in product((1, -1), repeat=3)]
        def cnf(rows):
            return (f"p cnf 3 {len(rows)}\n"+"".join(f"{a} {b} {c} 0\n" for a, b, c in rows)).encode()
        steps = b"1 2 0\n1 -2 0\n1 0\n-1 2 0\n0\n"
        self.assertEqual(self.check(steps, cnf(clauses), False).stdout, b"VERIFIED 3 8 5 0\n")
        for i in range(len(clauses)):
            # Every proper subformula is satisfiable.
            small = cnf(clauses[:i]+clauses[i+1:])
            self.assertNotEqual(self.check(steps, small, False).returncode, 0)
        self.assertNotEqual(self.check(b"d 3 1 2 0\n"+steps, cnf(clauses), False).returncode, 0)
