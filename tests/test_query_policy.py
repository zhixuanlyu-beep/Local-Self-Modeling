from unittest import TestCase

from local_self_modeling.query_policy import (
    adjacency, check_replay, cycles, frozen, ranks, receipts, source,
)
from local_self_modeling.cycle_learning import classify, orbit


class QueryPolicyTests(TestCase):
    def test_independent_responses_and_terminal_maps(self):
        actions = receipts(True)
        self.assertEqual(actions,receipts(False))
        data = source("query-policy")
        for group in data["runs"]:
            universal = [i+1 for i,x in enumerate(group["epochs"])
                         if all(r[0]==1022 for r in x["frozen"]["tasks"])]
            if group["rule"]=="repeat":
                epoch = {(False,False):27,(False,True):42,(True,False):3,(True,True):5}[
                    group["reverse"],group["descending"]]
                self.assertEqual(universal,list(range(epoch,65)))
                self.assertEqual(len({x["frozen"]["exits"] for x in group["epochs"][epoch-1:]}),1)
            else:
                self.assertEqual(universal,[])
                self.assertEqual(group["epochs"][-1]["runs"][-1]["success"],group["rule"]=="always")

    def test_transient_labels_do_not_suffice(self):
        edges = [0,0,3,2,2]
        for audit in (False,True):
            self.assertEqual(cycles(edges,audit),[[2,3]])
            self.assertEqual(ranks(edges,[0,0,0,0,255],audit),[0,0,1])
            self.assertEqual(ranks(edges,[0,0,0,255,0],audit),[2,1,3])

    def test_frozen_reachability(self):
        from base64 import b64decode
        actions = receipts(False)
        for g in source("query-policy")["runs"]:
            data = g["epochs"][-1]["frozen"]
            pos = bytes(2)+b64decode(data["exits"])
            check_replay(data,frozen(adjacency(9,True,g["reverse"]),pos,actions,True),"final")

    def test_cycle_obstruction_and_all_graphs(self):
        for graph in ([[1],[0,2],[1]],[[1,2],[0,2],[0,1]]):
            self.assertEqual(classify(graph,True),classify(graph,False))
            self.assertEqual(classify(graph,False)["feasible"],len(graph[0])==2)
        for row in source("cycle-learning")["small"]:
            self.assertEqual(row["sure"],row["states"] if row["feasible"] else 0)
            if row["witness"]:
                w = row["witness"]
                self.assertEqual(w["path"][w["prefix"]],w["path"][-1])
                for exits,v,_ in w["path"]:
                    self.assertLess(len(orbit(exits,v,True)[1]),row["n"])
