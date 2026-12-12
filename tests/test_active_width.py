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

    def test_residual_and_retry(self):
        from local_self_modeling import active_cell_width_residual_reference as residual
        from local_self_modeling import active_cell_width_retry as retry
        archive = read_validation(ROOT / "results/active-cell-width-residual.json.gz")
        rows = archive["routes"]
        self.assertEqual(len(rows), 124)
        self.assertEqual(sum(r["tested"] for r in rows), 1091052)
        self.assertEqual(sum(r["outcome"] == "reset" for r in rows), 118)
        self.assertTrue(all(r["tested"] == 65536 for r in rows if r["outcome"] == "unknown"))
        for record in (rows[0], rows[-1]):
            groups = read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]
            source = groups[0 if record["size"]==5 else 5]["runs"][record["seed"]]
            residual.audit(source, record)
            with self.assertRaises(EvidenceError):
                residual.audit(source, dict(record, tested=0))
        followup = read_validation(ROOT / "results/active-cell-width-retry.json.gz")
        self.assertEqual(followup, retry.evidence())
        self.assertEqual(retry.verify(followup), 6)
        self.assertTrue(all(r["outcome"] == "reset" for r in followup["routes"]))
        followup["routes"][0]["tested"][0][1] = ""
        with self.assertRaises(EvidenceError):
            retry.verify(followup)
