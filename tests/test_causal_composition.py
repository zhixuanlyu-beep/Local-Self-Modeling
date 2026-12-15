import unittest
from itertools import product
from local_self_modeling.causal_composition import FAMILIES, learn, study

def reference_step(family, k, x, j):
    x ^= j
    a, b, c = f"{x:03b}"
    if family == "reversible":
        if k == 0:
            c = str(int(c) ^ (int(a) * int(b)))
        else:
            a, b, c = b, c, a
    elif k == 0:
        c = str(int(a) * int(b))
    else:
        a = str(max(int(b), int(c)))
    return int(a + b + c, 2) ^ j

class CompositionTest(unittest.TestCase):
    def test_independent_state_composition(self):
        result = study()
        for f in FAMILIES:
            conflict = erased = changed = 0
            for ba, bb, x in product(range(8), repeat=3):
                mx = reference_step(f, 0, x, ba)
                my = reference_step(f, 1, x, bb)
                end_ab = reference_step(f, 1, mx, bb)
                end_ba = reference_step(f, 0, my, ba)
                conflict += end_ab != end_ba
                for row, bit in product(range(8), (1,2,4)):
                    new_ab = reference_step(f, 1, mx ^ (bit if x == row else 0), bb)
                    new_ba = end_ba ^ (bit if my == row else 0)
                    changed += (end_ab,end_ba) != (new_ab,new_ba)
                    erased += x == row and end_ab == new_ab
            r = result[f]
            self.assertEqual((r["conflict_initial_states"],r["conflict_goals"]), (conflict,2*conflict))
            self.assertEqual(r["active_changes"], changed)
            self.assertEqual(r["transit_effect_erased"], erased)
            self.assertEqual(r["exact_intervention_vectors"], 12288)
            self.assertEqual(r["sham_unchanged"], 12288)
            self.assertEqual((r["output_spoof_matches_active"],r["output_spoof_path_rejected"]), (changed, changed))
            self.assertEqual(r["planned_mask_correct"], 4096)
            self.assertEqual(r["compiled_mask_correct"], 4096)
            self.assertEqual(r["order_blind_mask_correct"], 4096-2*conflict)

    def test_training_interface_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            learn([(0,0,1)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            learn([(0,0,1),(0,0,2)])

if __name__ == "__main__":
    unittest.main()
