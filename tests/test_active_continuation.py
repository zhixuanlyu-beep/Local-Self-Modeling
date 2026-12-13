import unittest
from copy import deepcopy

from local_self_modeling import active_cell_continuation as engine
from local_self_modeling import active_cell_continuation_reference as check
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ActiveContinuationTests(unittest.TestCase):
    def test_original_width_paths_and_controls(self):
        archive = read_validation(ROOT / "results/active-cell-continuation.json.gz")
        self.assertEqual(engine.evidence(), archive)
        rows = archive["rows"]
        self.assertEqual(len(rows), 292)
        for size, lost, recovered, immediate in ((5, 30, 2, 30), (8, 262, 16, 183)):
            group = [row for row in rows if row["size"] == size]
            self.assertEqual(sum(row["overwrite"]["permitted_losses"]>0 for row in group), immediate)
            self.assertEqual(sum(row["overwrite"]["losses"]>0 for row in group), lost)
            self.assertEqual(sum(row["overwrite"]["recoveries"]>0 for row in group), recovered)
            for row in group:
                self.assertEqual(row["veto"]["perfect_steps"], 4096)
                self.assertGreater(row["veto"]["commits"], 0)
        delayed = next(row for row in rows if row["overwrite"]["permitted_losses"]==0)
        self.assertGreater(delayed["overwrite"]["first_loss"], 1)

    def test_reject_false_persistence_and_mutations(self):
        archive = read_validation(ROOT / "results/active-cell-continuation.json.gz")
        with self.assertRaises(EvidenceError):
            check.verify(dict(archive, rows=archive["rows"][:-1]))
        for field, value in (("first_loss", None), ("sha256", ""), ("perfect_steps", 4096)):
            bad = deepcopy(archive)
            bad["rows"][0]["overwrite"][field] = value
            with self.assertRaises(EvidenceError):
                check.verify(bad)
        archive["rows"][0]["escape"][-1] = 392
        with self.assertRaises(EvidenceError):
            check.verify(archive)
