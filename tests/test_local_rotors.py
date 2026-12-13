from unittest import TestCase

from local_self_modeling.local_rotors import adjacency, cover, source, tiny


class LocalRotorTests(TestCase):
    def test_wrong_endpoint_counterexample(self):
        graph = adjacency(2,False)
        positions = dict.fromkeys(graph,0)
        trace = [2]
        for _ in range(5):
            v = trace[-1]
            k = positions[v]
            child = graph[v][k]
            positions[child] = (k+1)%len(graph[v])
            trace.append(child)
        self.assertEqual(trace,[2,3,6,7,3,6])
        path = cover(graph,2,dict.fromkeys(graph,0),False)
        self.assertEqual(set(path),set(graph))
        self.assertEqual(tiny(False),tiny(True))

    def test_query_arcs_and_all_starts(self):
        data = source("local-rotors")
        self.assertEqual(data["small"]["cases"],6*6*3**6)
        self.assertEqual(len(data["small"]["times"]),17)
        for r in data["queries"]:
            graph = adjacency(9,True,r["reverse"])
            path = r["path"]
            self.assertEqual(set(path[:r["split"]]),set(graph))
            self.assertEqual(set(path[r["split"]-1:]),set(graph))
            self.assertEqual(sum(r["visits"]),len(path)-1)
            self.assertEqual(r["bits"],4024)
            self.assertTrue(all(y in graph[x] for x,y in zip(path,path[1:])))
            self.assertEqual(sum(t[1] is not None for a in r["runs"] for t in a["tests"]),694)

    def test_inversion_and_blockage(self):
        for r in source("local-rotors")["joint"]:
            first,*tail = r["epochs"]
            self.assertEqual(r["frozen"][0],r["frozen"][-1])
            if r["profile"]=="blocked":
                self.assertEqual(first["distinct"],262144)
                self.assertFalse(first["success"])
                self.assertFalse(tail)
            else:
                self.assertTrue(first["success"] and tail[0]["success"])
