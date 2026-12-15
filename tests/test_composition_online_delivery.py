from functools import cache
import unittest

from local_self_modeling.composition_no_reset import cases, solve
from local_self_modeling.composition_online_delivery import online, study


def possible(laws, menu, bound):
    def output(world, prefix):
        t, e, q = laws[world]
        for a in prefix:
            i = 2*q+a
            b, q = e[i],t[i]
        return b

    @cache
    def w(worlds, prefix, remaining):
        if remaining == 0:
            return False
        for a in (0,1):
            seq = prefix + (a,)
            split = {b: tuple(i for i in worlds if output(i,seq) == b) for b in (0,1)}
            if all(not owners or (b == 1 and seq[-4:] in menu)
                   or w(owners,seq,remaining-1) for b,owners in split.items()):
                return True
        return False

    return w((0,1), (), bound)


class OnlineDeliveryTest(unittest.TestCase):
    def test_all_former_impossible_cases_are_rescued_at_exact_budget(self):
        counts = {7:0,8:0}
        for laws, menu in cases():
            if solve(laws,menu,"control")[0] is None:
                d, _ = online(laws,menu)
                self.assertFalse(possible(laws,menu,d-1))
                self.assertTrue(possible(laws,menu,d))
                counts[d] += 1
        self.assertEqual(counts,{7:22,8:22})

    def test_exhaustive_score(self):
        result = study()
        self.assertEqual(result["commands_histogram"], {"5":2516,"6":702,"7":216,"8":46})


if __name__ == "__main__":
    unittest.main()
