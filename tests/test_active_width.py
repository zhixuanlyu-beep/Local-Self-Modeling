import unittest
from copy import deepcopy

from local_self_modeling import active_cell_width as engine, active_cell_width_reference as reference
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class FixedWidthTests(unittest.TestCase):
    def test_all_sources(self):
        archive = read_validation(ROOT / "results/active-cell-width.json.gz")
        self.assertEqual(archive, engine.evidence())
        self.assertEqual(reference.verify(archive), 1024)
        rows = archive["witnesses"]
        self.assertTrue(all(row["core"] == 16 for row in rows[256:512]))
        for i, hits in enumerate((256, 256, 151, 237)):
            group = rows[256*i:256*i+256]
            self.assertEqual(sum(r["confirmation"] is not None for r in group), hits)

    def test_saturated_three_extra_signatures(self):
        nodes, ports = reference.initial(1, 0, None)
        for i in range(16):
            nodes[i][2] |= 1
        # Core = 16 copies of constant one at tick one. Force all three
        # remaining signatures in its leaves, with two duplicates on outputs.
        nodes[16:] = [[1, 0, 0], [1, 0, 4], [1, 0, 1], [1, 0, 0], [1, 0, 4]]
        ports[:2] = [19, 20]
        setup = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
        route = engine.witness(("boundary", 0, nodes, ports), setup["edits"][setup["reset"]:])
        self.assertEqual((route["core"], route["spare"]), (16, 2))
        self.assertIsNotNone(route["blank"])
        reference.audit((nodes, ports), route, "boundary", 0)
        for field in ("sha256", "switch", "spare", "confirmation"):
            damaged = deepcopy(route)
            damaged[field] = None
            with self.assertRaises(EvidenceError):
                reference.audit((nodes, ports), damaged, "boundary", 0)
