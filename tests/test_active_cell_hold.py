from unittest import TestCase

from local_self_modeling import active_cell_hold as engine, active_cell_hold_reference as audit
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.validation import read_validation


class ActiveCellHoldTests(TestCase):
    def test_certificates_and_terminal_flips(self):
        for n in (5,8):
            run = engine.run(n, None)
            self.assertEqual(audit.replay(run, n, None), run)
            for epoch in run["epochs"]:
                changes = [sum(t["commands"][j]!=t["commands"][0] for t in epoch["tasks"])
                           for j in range(1,n+1)]
                self.assertEqual(changes, [0,16,0,8,0]+[0]*(n-5))

    def test_ports_and_late_target(self):
        for drift in (0,1):
            nodes, ports = engine.target(5, drift)
            for t in range(16):
                first, success, count, timeout = engine.task((nodes, ports), t, drift)
                valid, data = audit.trial(list(nodes), list(ports), t, drift)
                self.assertEqual((first,success,count,timeout), (data["probes"][0][2],valid,2,0))
                self.assertEqual(success, 1)
                _, peer = audit.trial(list(nodes), list(ports), t^1, drift)
                self.assertEqual(data["frozen"], peer["frozen"])
                self.assertNotEqual(data["commands"], peer["commands"])

    def test_corruption_and_missing_control(self):
        report = read_validation(ROOT/"results/active-cell-hold.json.gz")
        row = report["runs"][0]
        for field in ("successes", "code", "success"):
            row["epochs"][0][field] ^= 1
            with self.assertRaises(EvidenceError):
                audit.verify(report)
            row["epochs"][0][field] ^= 1
        row["epochs"][1]["events"] = row["epochs"][0]["events"]
        with self.assertRaises(EvidenceError):
            audit.replay(row, 5, None)
        report["runs"].pop()
        with self.assertRaises(EvidenceError):
            audit.verify(report)

    def test_random_replay(self):
        row = engine.run(5,0)
        self.assertEqual(audit.replay(row,5,0), row)
