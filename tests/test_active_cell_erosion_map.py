from subprocess import CalledProcessError, check_output
from tempfile import TemporaryDirectory
from unittest import TestCase

from local_self_modeling.active_cell_erosion_map import (
    ROOT, SEEDS, compile_walk, experiment, hit, maps, read_validation, simulate,
)
from local_self_modeling.active_cell_erosion_sparse import distances, summarize
from local_self_modeling.evidence import EvidenceError


class PermissionTests(TestCase):
    def test_distance_and_hold_certificates(self):
        self.assertEqual(maps(True),maps(False))
        self.assertEqual(maps(True)["permissions"],[None]*7+[[w,0,0] for w in range(7,16)])
        self.assertEqual(distances(True),distances(False))
        a,b = distances(True)
        self.assertEqual([a["common"],b["common"]],[[],[14]])
        for row in a,b:
            for col in row["distances"]:
                self.assertEqual([col.count(i) for i in range(5)],[1,4,6,4,1])

    def test_independent_trace_reader(self):
        with TemporaryDirectory() as f, TemporaryDirectory() as g, TemporaryDirectory() as h:
            main = compile_walk(f,"active_paired.cpp")
            other = compile_walk(g,"active_paired_reference.cpp")
            audit = compile_walk(h,"erosion_map_audit.cpp")
            for arm in range(20,25):
                job = (5,arm,15,4096,True)
                self.assertEqual(experiment((main,audit,False,*job)),experiment((other,audit,True,*job)))
            raw = bytearray()
            simulate((main,5,20,15,4096),stream=raw)
            args = [audit,"5","20","4096","0"]
            counts = list(map(int,check_output(args,input=raw).split()))
            self.assertGreater(counts[-2],0)
            event = 18*(counts[-2]-1)
            for index in (5,6,8+2*counts[-1],16):
                data = raw.copy()
                data[event+index] ^= (16<<counts[-1]) if index==6 else 1
                with self.assertRaises(CalledProcessError):
                    check_output(args,input=data)
            with self.assertRaises(CalledProcessError):
                check_output(args,input=raw[:-18])

    def test_all_counterfactuals(self):
        base = read_validation(ROOT/"results/active-cell-erosion-map.json.gz")
        self.assertEqual(len(base["groups"]),6)
        self.assertFalse(any(hit(r) for g in base["groups"] for r in g["runs"]))
        report = read_validation(ROOT/"results/active-cell-erosion-sparse.json.gz")
        self.assertEqual(report["certificate"],distances(True))
        self.assertEqual(len(report["groups"]),10)
        for i,g in enumerate(report["groups"]):
            self.assertEqual([x["seed"] for x in g["runs"]],list(SEEDS))
            for k,v in summarize(g["runs"]).items():
                self.assertEqual(g[k],v)
            for j,r in enumerate(g["runs"]):
                if i%5<3:
                    self.assertEqual(dict(r,intervention=None),base["groups"][3*(i//5)+i%5]["runs"][j])
                if r["first"]:
                    self.assertEqual(r["first"],r["intervention"]["first"])
                    self.assertEqual(r["seed"],r["intervention"]["seed"])
                else:
                    self.assertIsNone(r["intervention"])
            rows = [dict(x) for x in g["runs"] if x["first"]]
            rows[0]["intervention"] = None
            with self.assertRaises(EvidenceError):
                summarize(rows)
