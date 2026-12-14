from unittest import TestCase

from local_self_modeling.cycle_components import examine, source


class ComponentTests(TestCase):
    def test_off_path_failure(self):
        data = source("cycle-components")
        self.assertEqual(len(data["rows"]),85)
        self.assertEqual(sum(x["states"] for x in data["rows"]),13390)
        altered = data["query"]["altered"]
        self.assertEqual(altered["cycles"][0],[2,3])
        self.assertEqual([x[0] for x in altered["tasks"]],[1020]*6+[1022]+[1020]*9)
        self.assertEqual(sum(x["relocate"]-x["stay"] for x in data["rows"]),60)

    def test_two_sides_of_path(self):
        g = [[1],[0,2],[1,3],[2]]
        item = examine(g,2,True)
        self.assertEqual(item,examine(g,2,False))
        self.assertTrue(item["disjoint"])
        self.assertLess(item["stay"],item["states"])
        self.assertEqual(item["relocate"],item["states"])
        impossible = examine(g,4,True)
        self.assertEqual((impossible["stay"],impossible["relocate"]),(0,0))
