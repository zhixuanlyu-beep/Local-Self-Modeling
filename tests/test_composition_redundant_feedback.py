import json
from pathlib import Path
import unittest

from local_self_modeling.composition_delivery_feedback import game


class RedundantFeedbackTest(unittest.TestCase):
    def test_redundancy_witness_and_confirmation_at_one_event(self):
        path = Path(__file__).resolve().parents[1] / "results/composition-redundant-feedback.json"
        r = json.loads(path.read_text())
        low = sum(v for k,v in r["command_depths_1_2_3_reports"].items()
                  if k.startswith("impossible/impossible/"))
        self.assertEqual(low,44)
        for example in r["witnesses"].values():
            laws, menu = example["laws"], example["menu"]
            self.assertEqual([game(laws,menu,1,n)[0] for n in (1,2,3)], example["commands"])
        for truth in (0,1):
            legal = [vote for vote in range(8) if (vote ^ (7*truth)).bit_count() <= 1]
            self.assertTrue(all(int(v.bit_count()>=2) == truth for v in legal))
