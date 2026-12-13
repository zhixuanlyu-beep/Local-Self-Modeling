import unittest
from itertools import product

from local_self_modeling import active_cell_reuse as build, active_cell_reuse_reference as check
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ActiveReuseTests(unittest.TestCase):
    def test_case_cover(self):
        # Each function is absent, first-only, or represented in the core.
        for placement in product(range(3), repeat=4):
            inner = {i for i, location in enumerate(placement) if location == 2}
            leaves = {i for i, location in enumerate(placement) if location == 1}
            if not inner:
                continue
            for count in range(1, 17):
                if len(inner)>count or (count>8 and not (0 in inner or 3 in inner)):
                    continue
                if count>8 and inner=={3}:
                    continue
                for f in inner | leaves:
                    for n in (19, 20, 21):
                        branch = check.classify(n, count, inner, leaves, f, 3 in inner)
                        self.assertNotEqual(branch, "unresolved", (n, count, inner, leaves, f))

    def test_delayed_and_saturated(self):
        archive = read_validation(ROOT / "results/active-cell-reuse.json.gz")
        self.assertEqual(len(archive["witnesses"]), 1664)
        route = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
        assembly = route["edits"][route["reset"]:]
        tested = set()
        for s, r in zip(check.sources(), archive["witnesses"], strict=True):
            if r["branch"] in tested:
                continue
            self.assertEqual(build.witness(s, assembly), r)
            check.audit(s, r)
            with self.assertRaises(EvidenceError):
                check.audit(s, dict(r, confirmation=-1))
            tested.add(r["branch"])
        self.assertEqual(tested, {"two-free", "direct", "one-clock", "reuse-socket",
                                  "delayed", "paired", "root", "unresolved"})
        archive["witnesses"].pop()
        with self.assertRaises(EvidenceError):
            check.verify(archive)
