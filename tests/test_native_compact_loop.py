from hashlib import sha256
from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling.active_cell_persistence import compile_walk
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.joint_emergence import ROOT
from local_self_modeling.native_compact_loop import AUDIT, Loop, assemble, input_bits, schedule
from local_self_modeling.native_compact_cost import compose
from local_self_modeling.native_loop_composition import batch, netlist, terminal
from local_self_modeling.validation import read_validation


class LoopTests(TestCase):
    def test_all_ports_and_inversion(self):
        data = read_validation(ROOT/"results/native-compact-loop.json.gz")
        self.assertEqual(data,assemble(data["orders"]))
        self.assertEqual(sum(r["cases"] for r in data["controls"]),1488)
        self.assertEqual(len(schedule()),33)
        for trial in data["orders"].values():
            rows = [r["ports"] for r in trial["records"]]
            self.assertTrue(all((r[4]&65535)==0 for r in rows[:20]))
            self.assertEqual(rows[20][4]&65535,65535)
            self.assertEqual(rows[29][2]>>18&65535,65535)
            self.assertEqual(rows[29][4]&65535,0xaaaa)
            self.assertEqual([row[5]>>98 for row in rows[28:31]],[5,1,5])
            self.assertEqual(rows[30][4]&65535,65535)
            for i in range(6):
                rows[29][i] ^= 1
                with self.assertRaises(EvidenceError):
                    assemble(data["orders"])
                rows[29][i] ^= 1
        data["orders"]["fifo"]["records"].pop(0)
        with self.assertRaises(EvidenceError):
            assemble(data["orders"])

    def test_timing_and_packet_cost(self):
        data = read_validation(ROOT/"results/native-loop-composition.json.gz")
        graph,outputs = Loop.graph()
        raw,cones = netlist(graph,outputs)
        self.assertEqual(sha256(raw).hexdigest(),data["program_sha256"])
        self.assertEqual(cones,data["dependencies"])
        self.assertEqual(compose(data,data["erasures"],sum(map(len,AUDIT))),data["costs"])
        self.assertEqual(data["ports"],609)
        for cost in data["costs"].values():
            self.assertEqual(cost["total"],391411)
        for endpoint,late in (("before.0","q.1"),("queried.0","g.0"),
                              ("predicted.0","nextq.1"),("nextqueried.0","nextg.0")):
            with self.assertRaises(EvidenceError):
                netlist(graph,dict(outputs,**{endpoint:late}))
        for bad in ((124,0,0),(-1,0,0),(1,4096,1),(1,0,2)):
            with self.assertRaises(ValueError):
                input_bits(*bad)

    def test_traces_and_nonrecoveries(self):
        data = read_validation(ROOT/"results/native-loop-composition.json.gz")
        rows = data["runs"]
        self.assertEqual([r["seed"] for r in rows],[*range(32),*range(256,320)])
        for i,seeds in enumerate(([15],[15,29,300])):
            self.assertEqual([r["seed"] for r in rows if r["epochs"][i]["idle"]],seeds)
        for suffix,group,start in (("",0,0),("-check",1,32)):
            parent = read_validation(ROOT/f"results/active-cell-compact{suffix}.json.gz")
            for index,run in enumerate(parent["groups"][group]["runs"],start):
                for epoch,p in zip(rows[index]["epochs"],run["epochs"],strict=True):
                    self.assertEqual(terminal(p),epoch["state"])
                    for field in epoch.keys()-{"state"}:
                        self.assertEqual(epoch[field],p[field])

    def test_compiled_interpreter(self):
        with TemporaryDirectory() as f, TemporaryDirectory() as g:
            rows = batch(compile_walk(f,"compact_loop_walk.cpp"),
                         compile_walk(g,"active_paired_reference.cpp"),256,64,64)
            self.assertEqual(rows[-1]["seed"],319)
