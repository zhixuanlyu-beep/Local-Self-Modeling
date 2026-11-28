from itertools import islice
import unittest
from unittest.mock import patch

from local_self_modeling.framework import SLOTS, assemble
from local_self_modeling.framework_local_progress import COMMIT, FIRST_SAMPLE, attempts
from local_self_modeling.framework_noise import Faults
from local_self_modeling.framework_permit import PermitBody


class LocalProgressTests(unittest.TestCase):
    def setUp(self):
        self.wiring = assemble(1563, SLOTS)
        self.router = [1, 0, 0, 1]
        self.body = PermitBody("standard", (0, 0), 1)

    def run_request(self, advance):
        return attempts(self.body, self.wiring, self.router, 0, advance,
                        lambda _: (Faults(0, 1), Faults(2, 3)))

    def test_only_the_selected_phase_is_sampled_during_unrelated_churn(self):
        def advance(_index, boundary):
            self.body.revise((1 - boundary % 2, 0))

        with patch.object(self.body, "sample", wraps=self.body.sample) as sample:
            result, = islice(self.run_request(advance), 2)
        self.assertEqual(result["outcome"], 0)
        self.assertEqual([call.args for call in sample.call_args_list], [(self.wiring.sensor, 1)] * 4)

    def test_retry_uses_fresh_acquisition_after_mixing_two_effects(self):
        def advance(index, boundary):
            if index == 0 and boundary == FIRST_SAMPLE + 3:
                self.body.revise((0, 1))

        results = attempts(self.body, self.wiring, self.router, 0, advance,
                           lambda _: (Faults(0), Faults(2, 3)))
        canceled, complete = islice(results, 3)
        self.assertEqual(canceled, {"failure": "ambiguous_measurement", "outcome": None})
        self.assertEqual((complete["predicted_effect"], complete["outcome"]), (1, 0))

    def test_late_writes_cancel_past_previous_retry_budget(self):
        def advance(index, boundary):
            if index < 7 and boundary == COMMIT:
                self.body.revise((0, 1 - index % 2))

        steps = list(islice(self.run_request(advance), 9))
        self.assertEqual([row["failure"] for row in steps], ["commit_revoked"] * 7 + [None])
        self.assertEqual([row["outcome"] for row in steps], [None] * 7 + [0])


if __name__ == "__main__":
    unittest.main()
