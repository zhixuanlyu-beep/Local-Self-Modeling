import unittest
from collections import defaultdict
from itertools import product
from local_self_modeling.composition_stateful_beliefs import solve

def exists_strategy(worlds, horizon):
    # Independent direct decision tree on the original state list, no ranks.
    if len({mode for _,mode,_ in worlds})==1:
        return True
    if horizon==0: return False
    for read in (False,True):
        groups=defaultdict(list)
        for rule,mode,reads in worlds:
            flips = {"hold":False,"always":True,"on_read":read,
                     "first_read":read and reads==0}[rule]
            groups[mode if read else None].append((rule, (mode+flips)%2, reads+read))
        if all(exists_strategy(g,horizon-1) for g in groups.values()):
            return True
    return False

class StateBeliefTest(unittest.TestCase):
    def test_adaptive_trees_and_exact_depth(self):
        laws=("hold","always","on_read","first_read")
        for group,d in ((laws,3),(laws[:1],1),(laws[:2],2),(("hold","first_read"),2)):
            start=list((rule,q,0) for rule,q in product(group,(0,1)))
            self.assertFalse(exists_strategy(start,d-1))
            self.assertTrue(exists_strategy(start,d))
            self.assertEqual(solve(group)["guaranteed_probe_count"],d)

    def test_unobserved_mode_stays_unresolved(self):
        self.assertIsNone(solve(("hold",),("quiet",))["guaranteed_probe_count"])
