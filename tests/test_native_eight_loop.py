from hashlib import sha256
from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling.active_cell_persistence import compile_walk
from local_self_modeling.erosion_permission_bound import source
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.native_compact_cost import compose
from local_self_modeling.native_eight_loop import Eight, assemble, plan
from local_self_modeling.native_loop_composition import batch, netlist, terminal


class NativeEightTests(TestCase):
    def test_all_eight_units_and_reversal(self):
        stream,trace,formed,stable = plan(True)
        self.assertEqual(len(stream),45)
        self.assertEqual((formed,stable),(29,37))
        self.assertEqual(plan(False)[1][stable-1][2]&65535,149)
        self.assertTrue(all(not (p[4]&65535) for p in trace[:27]))
        self.assertEqual(trace[27][4]&65535,65535)
        self.assertEqual([x[4]>>32 for x in trace[37:43]],[1,1,2,2,2,2])
        self.assertEqual([x[-1]>>134 for x in trace[36:40]],[15,11,10,10])
        self.assertEqual([x[4]&65535 for x in trace[39:43]],[20800,62400,63445,65535])
        self.assertEqual([x[2]&131071 for x in trace[-2:]],[65535,65535])
        self.assertEqual(len(Eight.state),138)
        self.assertEqual(len(Eight.ports),873)

    def test_stages_and_no_early_goal(self):
        graph,outputs = Eight.graph()
        for key,value in (("before.0","q.0"),("queried.0","g.1"),
                          ("predicted.0","nextq.0"),("nextqueried.0","nextg.1")):
            with self.assertRaises(EvidenceError):
                netlist(graph,dict(outputs,**{key:value}),Eight)
        data = source("native-eight-loop")
        self.assertEqual(data,assemble(data["orders"]))
        for order in data["orders"].values():
            for i in range(6):
                ports = order["records"][37]["ports"]
                ports[i] ^= 1
                with self.assertRaises(EvidenceError):
                    assemble(data["orders"])
                ports[i] ^= 1

    def test_endpoint_stream_and_cost(self):
        data = source("native-eight-composition")
        raw,cones = netlist(*Eight.graph(),Eight)
        self.assertEqual(data["program_sha256"],sha256(raw).hexdigest())
        self.assertEqual(data["dependencies"],cones)
        self.assertEqual(data["costs"],compose(data,data["erasures"],324))
        self.assertEqual(len(raw.splitlines()[-1].split()),52+138)
        self.assertEqual([r["seed"] for r in data["runs"]],[*range(32),*range(256,320)])
        for suffix,group,start in (("",6,0),("-check",4,32)):
            old = source("active-cell-compact"+suffix)["groups"][group]["runs"]
            for i,run in enumerate(old,start):
                for e,prev in zip(data["runs"][i]["epochs"],run["epochs"],strict=True):
                    self.assertEqual(e["state"],terminal(prev))
                    for k in e.keys()-{"state"}:
                        self.assertEqual(e[k],prev[k])
        with TemporaryDirectory() as f, TemporaryDirectory() as g:
            rows = batch(compile_walk(f,"compact_loop_walk.cpp"),
                         compile_walk(g,"active_paired_reference.cpp"),0,32,64,recipe=Eight)
            self.assertEqual(rows[-1]["seed"],31)
