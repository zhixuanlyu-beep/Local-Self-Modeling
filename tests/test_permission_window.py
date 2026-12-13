from unittest import TestCase

from local_self_modeling.permission_window import acquisition, image_counts, source


class WindowPermissionTests(TestCase):
    def test_image_supports_and_binding_witnesses(self):
        counts = image_counts(False)
        self.assertEqual(counts,image_counts(True))
        self.assertEqual(sum(counts),4**16)
        self.assertEqual(counts[-1],4123173624)
        for route,n,full in (([0]*16,17,0),([i%4 for i in range(16)],625,256),
                             ([0]*13+[1,2,3],112,13)):
            a = acquisition(route,False)
            self.assertEqual(a,acquisition(route,True))
            self.assertEqual((a["total"],a["complete"]),(n,full))

    def test_written_slots_respect_window(self):
        data = source("permission-window")
        self.assertEqual(len(data["groups"]),6)
        for i,g in enumerate(data["groups"]):
            route = data["theory"]["acquisitions"][i%3]["route"]
            self.assertEqual(len(g["runs"]),96)
            for r in g["runs"]:
                for e in r["epochs"]:
                    for j,item in enumerate(e["bindings"]):
                        if item:
                            self.assertEqual(route[item[1]],j)
                        else:
                            self.assertEqual(e["eroded"][j],0)
            for buckets in g["comparisons"].values():
                self.assertEqual(sorted(sum(buckets,[])),[r["seed"] for r in g["runs"]])
