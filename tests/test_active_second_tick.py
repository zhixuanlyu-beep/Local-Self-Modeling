import unittest
from itertools import combinations, product

from local_self_modeling import active_cell_second_tick as engine
from local_self_modeling import active_cell_second_tick_reference as ref
from local_self_modeling.active_cell_reuse import signature, witness
from local_self_modeling.active_cell_width import encode, variant
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class SecondTickTests(unittest.TestCase):
    def test_abstract_cover(self):
        for placement in product(range(3), repeat=4):
            inner = {i for i in range(4) if placement[i]==1}
            outer = {i for i in range(4) if placement[i]==2}
            for c in (14, 15, 16):
                if not inner & {0, 3}:
                    continue
                for f, release in product(inner | outer, inner-{3}):
                    mode = ref.case(18, c, inner, outer, f, 3 in inner, release)
                    self.assertNotEqual(mode, "unresolved")
                    if mode=="mixed-root":
                        for r in (0, 1):
                            if not release >> r & 1:
                                self.assertTrue(all(not g >> r & 1 for g in inner))
                    if mode=="graft":
                        self.assertEqual(len(inner), 2)
                        self.assertEqual(len(outer), 2)
                        self.assertEqual(release, 0)
        for leaves in combinations(range(4), 2):
            avoid = [pair for pair in product(range(4), repeat=2) if not set(pair)&set(leaves)]
            self.assertEqual(len(avoid), 4)

    def test_program_all_first_responses(self):
        for x, y, t, row in product(range(3), range(3), range(16), range(4)):
            state = (((x, y, t), (0, 0, 0)), (0,)*4)
            f = signature(state[0][0])
            for item in engine.program_leaf(0, state[0], 1, row):
                for move in encode(state, item):
                    state = variant(*state, move)
                    self.assertEqual(signature(state[0][0]), f)
            a, b, table = state[0][0]
            for r in (0, 1):
                values = [0, r, 0, 0, 0, 1]
                self.assertEqual((table >> (2*values[a]+values[b]))&1, row>>r&1)

    def test_saturated(self):
        route = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
        assembly = route["edits"][route["reset"]:]
        for label, socket in product(("distinct", "equal", "mixed"), (0, 1)):
            nodes = [[5+2*i, 6+2*i, 9 if i==1 and label!="mixed" else 6] for i in range(7)]
            codes = [0, 2, 8, 10, 5, 7, 13, 15] if label=="distinct" else [0]*8
            nodes += [[1, 20, t] for t in codes]
            if label=="mixed":
                nodes += [[1, 20, 12], [1, 0, 5], [1, 0, 1]]
            else:
                nodes += [[20, 21, 6], [1, 0, 4], [1, 0, 1]]
            ports = [socket, 17, 15, 0]
            source = label, socket, nodes, ports
            record = witness(source, assembly, engine.choose, engine.prefix, 18)
            self.assertEqual(record["branch"], "mixed-root" if label=="mixed" else "graft")
            if label!="mixed":
                self.assertEqual(len(engine.graft(nodes, ports))>1, label=="distinct")
            ref.audit(source, record, ref.branch, 18, 90)
            with self.assertRaises(EvidenceError):
                ref.audit(source, dict(record, sha256=""), ref.branch, 18, 90)

    def test_matrix(self):
        archive = read_validation(ROOT / "results/active-cell-second-tick.json.gz")
        rows = archive["witnesses"]
        self.assertEqual(len(rows), 1792)
        self.assertTrue(all(r["confirmation"] is not None for r in rows[:1280]))
        self.assertEqual(sum(r["confirmation"] is None for r in rows), 56)
        rows.pop()
        with self.assertRaises(EvidenceError):
            ref.verify(archive)
