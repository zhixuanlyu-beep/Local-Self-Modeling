from unittest import TestCase

from local_self_modeling.erosion_address_trap import EDITS, feedback, score, variant
from local_self_modeling.erosion_prefix_trap import ROOT, read_validation, verify
from local_self_modeling.evidence import EvidenceError


class AddressTrapTests(TestCase):
    def test_short_paths(self):
        two = read_validation(ROOT/"results/erosion-address-trap.json.gz")
        self.assertEqual(two["accepted"],116**2)
        self.assertEqual(two["paths"],[[],[],[],[]])
        three = read_validation(ROOT/"results/erosion-address-depth.json.gz")
        self.assertEqual(three["totals"],[0,0,156,0])
        self.assertEqual(len(three["traps"][2]),100)
        self.assertEqual(sum(x["count"] for x in three["traps"][2]),156)
        for row in three["traps"][2]:
            program = (((0,0,0),)*5,(0,)*4)
            table = 0
            for i in row["path"]:
                child = variant(*program,i)
                j,table = feedback(table,score(program),score(child))
                self.assertIsNone(j)
                program = child
            self.assertEqual([list(x) for x in program[0]],row["cells"])
            self.assertEqual(list(program[1]),row["outputs"])
            self.assertEqual((score(program),table),(row["mask"],row["table"]))
            for move in EDITS:
                self.assertEqual(feedback(table,row["mask"],score(variant(*program,move))),(2,table))

    def test_all_erosion_choices(self):
        report = read_validation(ROOT/"results/erosion-prefix-trap.json.gz")
        self.assertIsNone(report["escape"])
        self.assertEqual(len(report["path"]),24)
        states = report["states"]
        self.assertEqual(len(states),64)
        for index,row in enumerate(states):
            self.assertEqual(row["mask"],16383)
            self.assertEqual(len(row["edges"]),116)
            for mask,j,*successors in row["edges"]:
                self.assertTrue(all(0<=s<len(states) for s in successors))
                if j==3:
                    self.assertEqual(successors,[index])
                elif j==2:
                    self.assertEqual(successors[0],index)
                    self.assertEqual(states[successors[1]]["table"],10)
                else:
                    self.assertIsNone(j)
                    self.assertEqual(mask,16383)
        report["states"][0]["edges"].pop()
        with self.assertRaises(EvidenceError):
            verify(report)
