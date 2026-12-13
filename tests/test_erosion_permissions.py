from unittest import TestCase

from local_self_modeling.erosion_permission_bound import ODD, path, source, uniform
from local_self_modeling.erosion_low_search import verify
from local_self_modeling.evidence import EvidenceError


class PermissionBoundTests(TestCase):
    def test_negative_controls_and_incomplete_searches(self):
        low = source("erosion-low-search")
        self.assertTrue(all(g["witness"] is None for g in low["groups"]))
        self.assertEqual({j for _,j in low["controls"][0]},{0})
        self.assertEqual({j for _,j in low["controls"][1]},{None})
        frontier = source("erosion-one-frontier")["runs"]
        self.assertEqual(len(frontier),32)
        self.assertTrue(all(r["outcome"]=="unknown" and r["size"]==513 for r in frontier))
        self.assertEqual(min((r["degree"],r["seed"]) for r in frontier),(5,17))
        low["groups"][0]["runs"].pop()
        with self.assertRaises(EvidenceError):
            verify(low)

    def test_zero_requires_one_conditional_clear(self):
        exits = source("erosion-perfect-exits")["groups"]
        self.assertEqual([[v["count"] for v in g["levels"]] for g in exits],
                         [[0,0,483],[0,0,0],[0,0,594],[0,0,0]])
        rows = source("erosion-permission-bound")["zero"]
        self.assertEqual([x["word"] for x in rows],list(range(16)))
        for row in rows:
            moves = [e[0] for e in row["path"]]
            p,events = path(moves,row["word"])
            self.assertEqual(events,row["path"])
            self.assertEqual(events[-2][2:], [2,64560,1,row["word"]])
            self.assertEqual(uniform(p,1,0),row["neighbors"])
            with self.assertRaises(EvidenceError):
                path(moves,row["word"]^1)

    def test_closed_component_and_direct_entrances(self):
        proof = source("erosion-permission-bound")
        data = source("erosion-one-component")
        self.assertEqual(data["outcome"],"closed")
        self.assertEqual(data["histogram"],[[2,ODD,1776]])
        self.assertEqual(data["edges"],[21488,0,184528,0,0])
        self.assertEqual(sum(data["edges"]),1776*116)
        self.assertEqual(data["sha256"],proof["component"]["sha256"])
        self.assertEqual(proof["component"]["entry"],1)
        for key,length in (("one",23),("two",3),("three",24)):
            events = proof[key]
            self.assertEqual(len(events),length)
            self.assertTrue(all(e[2] is None for e in events))
            self.assertEqual(path([e[0] for e in events])[1],events)
        self.assertEqual(proof["one"][-1][3:],[ODD,2,0])
        self.assertEqual(proof["covered"],proof["maps"]-4*2**48+6*2**32-4*2**16+1)
