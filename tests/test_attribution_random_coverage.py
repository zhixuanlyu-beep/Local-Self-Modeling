import unittest

from local_self_modeling.attribution_blind_coverage_study import reference_records
from local_self_modeling.attribution_calibration_study import SAFE, UNSAFE, classify
from local_self_modeling.attribution_random_coverage_study import (
    failure_mass, fault_witness, literal_distribution, literal_failure, probability_controls, product_can_finish,
    survival_terms,
)


class AttributionRandomCoverageTests(unittest.TestCase):
    def test_two_noninitial_modes_can_hide_each_half_of_a_conflict(self):
        outputs = fault_witness(3, 0)
        self.assertEqual(classify(reference_records(outputs, (0, 1))), SAFE)
        self.assertEqual(classify(reference_records(outputs, (0, 2))), SAFE)
        self.assertEqual(classify(reference_records(outputs, (0, 1, 2))), UNSAFE)

    def test_exact_tail_agrees_with_literal_physical_paths(self):
        kernel = ((10, 2, 0), (8, 2, 2), (12, 0, 0))
        terms = survival_terms(kernel, 0)
        for horizon in (0, 2, 4, 8):
            expected = literal_failure(literal_distribution(kernel, 0, horizon), 3)
            self.assertEqual(failure_mass(terms, horizon), expected)

    def test_continuing_progress_is_a_separate_assumption(self):
        self.assertTrue(product_can_finish(((0, 1), (0,))))
        self.assertFalse(product_can_finish(((0,), (0, 1))))
        controls = probability_controls((0, 4, 16))
        self.assertEqual(controls["hazards"][-1]["harmonic_survival"], (1, 17))
        self.assertEqual(controls["physical_calibration"]["cases"], 16)


if __name__ == "__main__":
    unittest.main()
