from collections import Counter
from pathlib import Path
import unittest

from local_self_modeling import native_free_transfer as transfer
from local_self_modeling import native_goal_relation as relation
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.validation import read_validation


def archive(name):
    return read_validation(Path(__file__).resolve().parents[1] / f"results/{name}.json.gz")


class NativeRelationTests(unittest.TestCase):
    def test_all_native_successors_and_ranks(self):
        data = archive("native-goal-relation")
        relation.audit(data)
        self.assertEqual(len(data["rows"]), 56)
        self.assertEqual(Counter(t for row in data["ranks"] for t in row),
                         {0: 64, 1: 192, 2: 1040, 3: 1408})
        self.assertEqual(len({tuple(relation.encode(r)) for r in range(13)}), 13)

    def test_reject_forged_success(self):
        data = archive("native-goal-relation")
        data["rows"][0][6] ^= 1
        with self.assertRaises(EvidenceError):
            relation.audit(data)

    def test_unpublished_then_frozen_causal_comparison(self):
        for _, early, normal, flipped in archive("native-goal-relation")["transfer"]:
            self.assertEqual(early, 0)
            self.assertEqual(normal[0] + flipped[0], 3)
            self.assertNotEqual(normal[2], flipped[2])
            self.assertEqual((normal[-1], flipped[-1]), (1, 0))

    def test_false_publication_is_retracted(self):
        data = archive("native-goal-relation")
        self.assertEqual([row[-2] for row in data["mixed"] if row[1] == 0], [1, 8, 2, 10])


class NativeTransferTests(unittest.TestCase):
    def test_perfect_joint_control_and_intervention_classes(self):
        data = archive("native-free-transfer")
        transfer.audit(data)
        hist = {1: Counter(), 2: Counter()}
        for run in data["runs"]:
            scores = tuple(sum(out == g for _, _, obs in run["rows"][mask::4]
                               for g, (_, out) in enumerate(obs)) for mask in range(4))
            hist[run["tasks"]][scores] += 1
        self.assertEqual(hist[2], {(8, 0, 0, 8): 26, (8, 8, 0, 0): 3, (8, 0, 8, 0): 3})
        self.assertEqual(sum(n for scores, n in hist[1].items() if scores[0] == 4), 32)

    def test_reject_changed_frozen_action(self):
        data = archive("native-free-transfer")
        data["runs"][32]["rows"][0][2][0][0] ^= 1
        with self.assertRaises(EvidenceError):
            transfer.audit(data)
