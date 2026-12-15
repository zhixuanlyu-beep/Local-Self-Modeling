import unittest
from itertools import product

from local_self_modeling import composition_mechanism_capacity as capacity
from local_self_modeling import composition_mechanism_size_holdout as size


def run(law, sequence):
    transition, emit, state = law
    answer = []
    for command in sequence:
        index = 2 * state + command
        answer.append(emit[index])
        state = transition[index]
    return answer


class MechanismTransferTests(unittest.TestCase):
    def test_known_capacity_quotient_and_budget(self):
        r = capacity.study()
        self.assertEqual(r["observation_partitions"], {1: 4, 2: 40, 3: 148, 4: 148})
        self.assertEqual(r["goal_conflicts"][2][3]["class_menu_conflicts"], 168)
        self.assertEqual((r["reset_trials"]["adaptive"], r["reset_trials"]["fixed"]), (4, 8))
        self.assertEqual((r["total_commands"]["adaptive"], r["total_commands"]["fixed"]), (11, 24))
        self.assertEqual(r["equivalent_pairs_checked"], 130816)

    def test_full_calibration_still_allows_opposite_unique_controls(self):
        r = size.study()
        w = r["witness"]
        low, high = w["two_state_law"], w["withheld_law"]
        for d in range(1, 4):
            for probe in product((0, 1), repeat=d):
                self.assertEqual(run(low, probe), run(high, probe))
        self.assertEqual([run(low, p)[-1] for p in w["menu"]], [1, 0])
        self.assertEqual([run(high, p)[-1] for p in w["menu"]], [0, 1])
        self.assertEqual(r["counts"]["compatible_out_of_class"], 2364)
        self.assertEqual(r["counts"]["uniquely_wrong_choice"], 714)
        self.assertEqual(r["counts"]["wrong_unique_menu_pairs"], 3480)


if __name__ == "__main__":
    unittest.main()
