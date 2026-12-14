from collections import Counter
from unittest import TestCase

from local_self_modeling.active_monotone_five_bound import additional
from local_self_modeling.active_monotone_five_code import evaluate, scalar, circuit
from local_self_modeling.query_policy import source


class FiveNodeTests(TestCase):
    def test_census_and_relaxation(self):
        old,expanded,all_signs = [source("active-monotone-five-"+suffix)["rows"]
                                  for suffix in ("code","feedback","constants")]
        self.assertEqual(sum(x["count"] for x in old),49152)
        self.assertEqual(sum(x["count"] for x in expanded),262144)
        self.assertEqual(sum(sum(x["counts"]) for x in all_signs),524288)
        self.assertEqual(Counter(x["pairs"] for x in old if not x["count"]),{3:16,4:6})
        missing = [i for i,x in enumerate(all_signs) if not sum(x["counts"])]
        self.assertEqual(len(missing),12)
        self.assertEqual(set(missing),{255-d for d in missing})
        bound = source("active-monotone-five-self")
        self.assertEqual(bound["missing"],missing)
        self.assertFalse(bound["extra"])
        for d in range(256):
            self.assertEqual(expanded[d]["original"],old[d]["count"])
            self.assertEqual(expanded[d]["count"],sum(all_signs[d]["counts"][1:3]))
            self.assertEqual(all_signs[d]["solutions"].count(None),32 if d in missing else 0)

    def test_late_source_feedback(self):
        for i in range(4):
            for j in range(4):
                for x in range(4):
                    a = i,j,6,9,x,14,1,7
                    self.assertEqual(evaluate(a),scalar(circuit(a)))

    def test_self_and_output_inputs(self):
        augmented = set(additional(False))
        self.assertTrue(augmented)
        self.assertEqual(augmented,set(additional(True)))
        self.assertTrue(all(x in range(256) and y in range(256) and b in range(16)
                            for x,y,b in augmented))
