import unittest
from array import array
from base64 import b64decode
from itertools import product

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import EDITS, ROOT, SIZE, pack
from local_self_modeling.joint_emergence_reference import unpack
from local_self_modeling.joint_protection import receipts
from local_self_modeling.joint_protection_reference import check_rule
from local_self_modeling.validation import read_validation


class JointProtectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = read_validation(ROOT / "results/joint-protection.json.gz")["profiles"]

    def test_exact_obstruction(self):
        for profile in ("standard", "repaired"):
            group = self.groups[profile]
            masks = b64decode(group["masks"])
            ranks = unpack(group["veto"]["shortest"], SIZE, ranks=True)
            for site, distance in enumerate(ranks):
                mixed = False
                if site % 16 in (3, 12):
                    mask = int.from_bytes(masks[2*site:2*site+2], "little")
                    # Goal zero. Recover the emitted command from effect and receipt.
                    pairs = set()
                    for index, (a, b, query) in enumerate(product(range(2), repeat=3)):
                        effect = (a, b)[query]
                        command = effect ^ 1 ^ (mask >> (2*index) & 1)
                        pairs.add((effect, command))
                    mixed = len(pairs) == 4
                self.assertEqual(mixed, distance < 0, site)
            self.assertEqual(ranks.count(-1), 16976)
            self.assertEqual(group["veto"]["almost_sure"], SIZE-16976)
            self.assertEqual(group["prefix"]["almost_sure"], SIZE)
        self.assertEqual(self.groups["blocked"]["prefix"]["possible"], 0)

    def test_witnesses(self):
        for name, group in self.groups.items():
            for rule in ("prefix", "veto"):
                path = group[rule]["success"]
                if name == "blocked":
                    self.assertIsNone(path)
                    self.assertEqual(group[rule]["failure"], [0])
                    continue
                self.assertEqual(path[0], 0)
                current = receipts(name, 0)
                for a, b in zip(path, path[1:]):
                    self.assertIn(a ^ b, EDITS)
                    proposed = receipts(name, b)
                    protected = current if rule == "veto" else current & ~(current+1)
                    self.assertFalse(protected & ~proposed)
                    current = proposed
                self.assertEqual(current, 65535)

    def test_delayed_lock_in(self):
        for profile in ("standard", "repaired"):
            for current, candidate in ((0, 1), (1, 3), (3, 19)):
                self.assertIn(current ^ candidate, EDITS)
                self.assertNotEqual(receipts(profile, current), 65535)
            self.assertEqual(receipts(profile, 19), 0x6a59)
            self.assertEqual(receipts(profile, 18), 0x2e1d)
            win = unpack(self.groups[profile]["veto"]["shortest"], SIZE, ranks=True)
            self.assertEqual(win[19], -1)
            self.assertGreater(win[18], 0)

    def test_corrupted_rank(self):
        row = self.groups["standard"]["veto"].copy()
        row["shortest"] = pack(array("i", [0])*SIZE)
        with self.assertRaisesRegex(EvidenceError, "distance"):
            check_rule([0]*SIZE, row, False)
