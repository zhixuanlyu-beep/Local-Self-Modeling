from itertools import product
import unittest

from local_self_modeling.composition_delivery_feedback import game


class FeedbackDeliveryTest(unittest.TestCase):
    def test_one_wrong_report_removes_unique_delivery_opportunity(self):
        laws = (((1,1,1,0),(0,1,0,0),1), ((0,1,2,2,1,2),(0,0,0,1,0,0),0))
        menu = ((1,0,1,1),(1,0,0,1))
        self.assertEqual(game(laws,menu,0)[0], 7)
        self.assertIsNone(game(laws,menu,1)[0])
        high = laws[1]
        for start,word in product(range(3),menu):
            q = start
            for a in word:
                i = 2*q+a
                bit,q = high[1][i],high[0][i]
            self.assertEqual(bit, start == 0 and word == menu[1])
        self.assertEqual(set(high[0][2:]),{1,2})

    def test_fourteen_command_policy_under_every_fault_position(self):
        laws = (((1,1,1,1),(0,1,1,0),0), ((1,1,2,2,2,0),(0,1,1,0,1,0),0))
        menu = ((0,0,1,0),(1,0,1,1))
        depth, policy = game(laws,menu,1)
        self.assertEqual(depth,14)
        durations = []
        for law, flipped in product(laws,range(-1,depth)):
            t,e,q = law
            path = policy
            actions = []
            while path != "delivered":
                cmd = path["action"]
                k = 2*q+cmd
                bit,q = e[k],t[k]
                path = path["reported"][bit ^ (len(actions)==flipped)]
                actions.append(cmd)
            self.assertIn(tuple(actions[-4:]),menu)
            self.assertEqual(bit,1)
            durations.append(len(actions))
        self.assertEqual(max(durations),depth)


if __name__ == "__main__":
    unittest.main()
