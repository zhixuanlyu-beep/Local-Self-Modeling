import unittest
from itertools import combinations, combinations_with_replacement
from local_self_modeling.composition_context_probes import patterns, points, shortest, solve

class ProbeBudgetTest(unittest.TestCase):
    def test_even_parity_witness_and_independent_fault_decoder(self):
        states = points("lossy", (0,3))
        self.assertEqual(states, (2,3,6,7))
        candidates = tuple(v for v in range(16) if v.bit_count()%2==0)
        self.assertEqual(patterns(states,"affine"), candidates)
        for d, cost in enumerate((3,4,7,8),1):
            lengths = (range(cost+1) if d<=3 else (cost-1,cost))
            feasible = {}
            for length in lengths:
                feasible[length] = False
                for indices in combinations_with_replacement(range(4),length):
                    msgs = [sum(((p>>i)&1)<<j for j,i in enumerate(indices)) for p in candidates]
                    if min((a^b).bit_count() for a,b in combinations(msgs,2)) >= d:
                        feasible[length] = True
                        break
            self.assertTrue(feasible[cost])
            self.assertFalse(any(v for n,v in feasible.items() if n<cost))
            self.assertEqual(shortest(candidates,4,d), cost)

    def test_histograms_cover_all_worlds(self):
        for result in solve().values():
            self.assertEqual(sum(result["distinguishable_states_histogram"].values()),64)
            for histogram in result["budgets_histogram"].values():
                self.assertEqual(sum(histogram.values()),64)
