"""Trusted bound across both population thresholds and the last two amendments."""
from copy import deepcopy
from itertools import product
from random import Random
import unittest

from local_self_modeling import anonymous_minority as policy
from local_self_modeling import anonymous_minority_checks as checks
from local_self_modeling.validation import canonical_json, read_json
from scripts import audit_anonymous_minority as audit


class MinorityTests(unittest.TestCase):
    def test_optimum_and_matching_controller(self):
        for k in [2, 3, 5, 9, 17, 63]:
            for n in [k, 2*k-1, 2*k, 2*k+1, 2*k+7]:
                expected = n+(n if n < 2*k else 2*k-(n == 2*k))
                self.assertEqual(policy.optimum(n, k), expected)
                for v in (0, 1):
                    example = policy.trusted(n, k, v)
                    self.assertEqual(len(example["word"]), expected)
                    if n > 2*k:
                        audit.verify_path(n, k, example, v, 0)

    def test_history_dependent_oracle(self):
        rng = Random(24584)
        for k in (2, 3, 5, 11, 64):
            for bit in (0, 1):
                history = []

                def answer(v, g):
                    self.assertEqual(v, history[-1][3] if history else bit)
                    a = v ^ rng.randrange(2)
                    b = g ^ int(any(e[1] for e in history[-3:])) ^ rng.randrange(2)
                    history.append((v, g, a, b))
                    return a, b

                n = 2*k+1
                item = policy.force(n, k, answer, bit)
                self.assertEqual(len(history), 4*k+1)
                self.assertEqual(audit.schedule(k, history)[:2], (item["switch"], item["r"]))
                bits = item["local"].copy()
                for (m, g, a, b), (i, goal) in zip(history, item["word"], strict=True):
                    self.assertEqual((m, g), (bits[i], goal))
                    self.assertNotEqual(a, item["z"][i] ^ (g*item["r"]))
                    self.assertLess(i, k if g else n)
                    bits[i] = b
                self.assertEqual(bits, item["final_local"])

    def test_all_answers_and_numbered_worlds(self):
        for k in (2, 3):
            row = checks.frontier(k)
            self.assertEqual(row, audit.tree(k))
            self.assertTrue(all(sum(column) > 0 for column in zip(*row["layers"])))
        self.assertEqual(audit.indexed(5, 2), 2*4**9)

    def test_each_amendment_has_a_counterplay(self):
        for k, omit in product((2, 3, 9, 32), ("guard", "late")):
            row = checks.control(k, omit)
            audit.control(row)
            changed = deepcopy(row)
            changed["events"][0][1] = 1
            with self.assertRaises(ValueError):
                audit.control(changed)
        with self.assertRaises(ValueError):
            checks.control(3, "unknown")

    def test_late_cases_and_mutations(self):
        for k in (2, 3, 40, 10000):
            rows = read_json(canonical_json(list(checks.terminals(k))))
            self.assertEqual(len(rows), 5)
            for row in rows:
                audit.terminal(row)
                row["leaves"].pop()
                with self.assertRaises(ValueError):
                    audit.terminal(row)
        for index, item in enumerate(checks.panel(19, 9)["paths"]):
            bit, kind = divmod(index, 3)
            audit.verify_path(19, 9, item, bit, kind)
            for changed in (dict(switch=0), dict(initial=-1), dict(bit=1-bit),
                            dict(word=[[10, 1]]+item["word"][1:])):
                with self.assertRaises(ValueError):
                    audit.verify_path(19, 9, {**item, **changed}, bit, kind)

    def test_reject_invalid_inputs(self):
        for n, k in [(5, 1), (3, 4), (2.0, 2), (5, True)]:
            with self.assertRaises(ValueError):
                policy.trusted(n, k)
        for bit in (True, 2, None):
            with self.assertRaises(ValueError):
                policy.trusted(7, 3, bit)
        with self.assertRaises(ValueError):
            policy.force(7, 3, lambda m, g: (0, 4))
        with self.assertRaises(ValueError):
            policy.challenge([0]*4, 5, 2, 1)


if __name__ == "__main__":
    unittest.main()
