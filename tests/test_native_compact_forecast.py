from unittest import TestCase

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.native_compact_forecast_reference import audit, update
from local_self_modeling.validation import read_validation


class NativeCompactTests(TestCase):
    def test_erosion_and_disabled(self):
        for table in range(16):
            self.assertEqual(update(table,0,65535,0,0),[0,0,table])
        for bit in range(12):
            self.assertEqual(update(15,1,43690,0,1<<bit),[65535,1,15])
        self.assertEqual(update(15,1,43690,0,0),[65535,1,11])
        self.assertEqual(update(0,1,43690,65535,0),[0,0,7])

    def test_staged_replays(self):
        report = read_validation(ROOT/"results/native-compact-forecast.json.gz")
        cases = report["runs"]
        self.assertEqual(len(cases),20)
        self.assertEqual([c["start"] for c in cases[4:]],list(range(16)))
        self.assertEqual(sum(len(c["inputs"]) for c in cases),170)
        for case in cases:
            audit(case)
            a,b = case["orders"]["fifo"],case["orders"]["lifo"]
            self.assertEqual(a["template"],b["template"])
            for x,y in zip(a["rows"],b["rows"],strict=True):
                self.assertEqual(x[:3],y[:3])
                self.assertEqual(x[-1],a["size"]+12)
                self.assertEqual(y[-1],b["size"]+12)
        for slot in range(3):
            row = cases[0]["orders"]["fifo"]["rows"][0]
            row[slot] ^= 1
            with self.assertRaises(EvidenceError):
                audit(cases[0])
            row[slot] ^= 1

    def test_all_changes(self):
        from local_self_modeling.native_compact_changes import verify
        report = read_validation(ROOT/"results/native-compact-changes.json.gz")
        for case,count,clears in zip(report["runs"],(23,44),(10,22),strict=True):
            audit(case)
            self.assertEqual(case["indices"],sorted(set(case["indices"])))
            self.assertEqual(len(case["indices"]),count)
            self.assertEqual(sum(e[1] for e in case["expected"]),clears)
            table = 0
            for row in case["expected"]:
                self.assertNotEqual(row[2],table)
                table = row[2]
        report["runs"][0]["omitted"] += 1
        with self.assertRaises(EvidenceError):
            verify(report,None)
