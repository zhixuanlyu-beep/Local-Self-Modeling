import unittest

from local_self_modeling.attribution_latch_study import inspect


class AttributionLatchTests(unittest.TestCase):
    def test_silent_even_batches_do_not_require_a_clock_bit(self):
        result = inspect((("",), ("a",), ("",), ("a",)), keep_replay=True)
        self.assertEqual(result["table"], (1, 0, 0, 1))
        self.assertEqual(result["update_tables"], 4)
        self.assertTrue(any(len(trace) == 3 for row in result["replay"] for _, trace in row["history"]))

    def test_odd_loss_and_spurious_receipts_have_distinct_witnesses(self):
        loss = inspect((("",), ("", "a"), ("",), ("a",)), keep_replay=True)
        spurious = inspect((("", "a"), ("a",), ("",), ("a",)), keep_replay=True)
        self.assertEqual(loss["word"], ())
        self.assertEqual(spurious["word"], ("a",))
        for row in (loss, spurious):
            self.assertEqual(row["update_tables"], 0)
            self.assertEqual(set(row["counterexample"]), {"00", "01", "10", "11"})
            self.assertEqual(set(row["fresh_collisions"]), {0, 1})


if __name__ == "__main__":
    unittest.main()
