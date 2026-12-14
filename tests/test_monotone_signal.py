from unittest import TestCase

from local_self_modeling.active_monotone_four_bound import STUDY, verify
from local_self_modeling.active_monotone_one_signal import decode
from local_self_modeling.active_monotone_five_code import scalar
from local_self_modeling.query_policy import source


class SignalTests(TestCase):
    def test_exact_cost_of_sharing(self):
        special = source("active-monotone-five-self")["missing"]
        early = source("active-monotone-one-signal")["rows"]
        late = source("active-monotone-one-carry")["rows"]
        four = source(STUDY)
        self.assertEqual(verify(four),49152)
        for a,b,c in zip(early,late,four["rows"],strict=True):
            self.assertEqual([x["labels"] for x in a["remaining"] if not sum(x["counts"])],
                             [29,46,209,226])
            self.assertFalse(b["unresolved"])
            self.assertTrue(all(x["counts"][1] for x in b["remaining"]))
            self.assertEqual(c["special"],special)
            self.assertEqual(len(c["excluded"]),90)

    def test_history_channel(self):
        for query in (False,True):
            nodes = [[4,1,10],[4,2,1],[5,2 if query else 4,8],[5,6,6],[7,3,0]]
            self.assertEqual(decode(10,1,8,6,not query),scalar(nodes))
        self.assertEqual(decode(10,1,8,6,True),29)
