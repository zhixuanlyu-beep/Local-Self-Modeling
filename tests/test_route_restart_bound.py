from unittest import TestCase

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.route_directed import certify
from local_self_modeling.route_padding import test_set as padded
from local_self_modeling.route_restart_bound import (
    direct_paths, obstruction, partition, source, supports, writes,
)


class RestartTests(TestCase):
    def test_directed_hits_and_misses(self):
        for group in source("route-directed")["groups"]:
            self.assertFalse(any("witness" in r for r in group["runs"]))
            self.assertEqual(max(r["best"] for r in group["runs"]), {0:115,3:112}[group["address"]])
        for group in source("route-directed-extended")["groups"]:
            j = group["address"]
            hits = [r["witness"] for r in group["runs"] if "witness" in r]
            self.assertEqual(len(hits), {0:4,3:2}[j])
            for hit in hits:
                moves = [x[0] for x in hit["events"]]
                self.assertEqual(certify(moves,j,True), hit)
                with self.assertRaises(EvidenceError):
                    certify(moves,j^1,True)
                with self.assertRaises(EvidenceError):
                    certify(moves+[0],j,True)

    def test_prior_unresolved_classes(self):
        data = source("route-restart-bound")
        for audit in (False,True):
            self.assertEqual(partition(audit),data["fixed"])
            self.assertEqual(supports(audit),data["stochastic"])
        resolved = data["fixed"]["resolved"]
        for j in (0,3):
            self.assertEqual(sum(r[2]==j for r in resolved),75)
        for row in data["failures"]:
            self.assertEqual(row["writes"],writes(row["address"],False))
            self.assertEqual(row["writes"]["cases"],17**3*3*16*2)
            self.assertTrue(all(x[2] is None for x in row["events"]))

    def test_padding(self):
        paths = direct_paths()
        for row in source("route-padding")["rows"]:
            j = row["address"]
            if j==1:
                self.assertGreater(row["escapes"],0)
                continue
            states = []
            obstruction(j,paths[j],True,veto_free=True,states=states)
            self.assertEqual(row,padded(j,row["width"],states,paths[j],True))
            self.assertEqual(bool(row["failures"]),j==3)
