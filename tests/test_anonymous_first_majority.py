import unittest
from collections import Counter
from itertools import product

from local_self_modeling import anonymous_first_majority as game
from local_self_modeling import anonymous_first_majority_checks as checks
from local_self_modeling.anonymous_capacity import replay, strikes
from local_self_modeling.anonymous_critical import restore
from local_self_modeling.anonymous_population import minimum
from scripts import audit_anonymous_first_majority as independent


class FirstMajorityTests(unittest.TestCase):
    def replay(self, rule, k, bit=0):
        out = game.challenge(rule, k, bit=bit)
        self.assertEqual(len(out["word"]), 4*k-1)
        self.assertEqual(len(out["paper"]), out["skipped"]+4*k-1)
        self.assertEqual(set(out["z"][:k]), {0, 1})
        self.assertTrue(all(i < k or not g for i, g in out["word"]))
        self.assertEqual(out["ranks"], sorted(set(out["ranks"]), reverse=True))
        self.assertEqual(replay(rule, out["r"], out["z"], out["initial"],
                                out["local"], out["word"]),
                         [out["final_shared"], out["final_local"]])
        return out

    def test_every_single_state_table(self):
        found = Counter()
        for rule in product(range(4), repeat=4):
            for bit in (0, 1):
                found[self.replay(rule, 4, bit)["branch"]] += 1
        self.assertEqual(sum(found.values()), 512)
        self.assertTrue(found["alternating"] and found["aligned"])

    def test_small_and_large(self):
        for k in (2, 3, 4, 11, 81, 300):
            for b in (0, 1):
                row = self.replay(strikes(k), k, b)
                if k <= 3:
                    self.assertEqual(row["branch"], "finite")
                else:
                    self.assertIsNotNone(row["clip"])

    def test_every_instruction(self):
        report = checks.opening()
        self.assertEqual(report, independent.opening(game.CERTIFICATE.read_text()))
        self.assertEqual(report["depth"], 6)
        self.assertEqual(len(report["seeds"]), 90)
        self.assertEqual(report["layers"][-3:], [9, 9, 9])
        for s in report["seeds"]:
            for u in independent.images(s):
                self.assertEqual(game.normalize(u), s)
                self.assertTrue(independent.basis(u))

    def test_missing_prerequisite_and_invalid_claims(self):
        for source in ("DdDdB 1", "DaAa 1", "DaAa 0\nDaAa 0", "dc 0", "DaAa 2",
                       "DAa 0", "dDdDdDdDd 0", "dDdDdDdD 1"):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    game.instructions(source)
                with self.assertRaises(ValueError):
                    independent.opening(source)
        self.assertEqual(game.instructions("DaAa 0"), {"DaAa": (0, 0)})

    def test_holds_at_minimum_separation(self):
        k = 18
        word = ""
        for t in range(game.WARMUP+4*k-1):
            c = "a" if t >= 14 and (t-14) % 6 == 0 else "d"
            word += c.upper() if t and t % 2 == 0 else c
        out = self.replay(checks.scripted(word), k)
        self.assertEqual(out["branch"], "alternating")
        self.assertEqual(out["skipped"], game.WARMUP)
        self.assertGreater(sum(not f for _, _, f in out["paper"]), 10)

    def test_width_one_and_two(self):
        for s in ("da", "db", "dc"):
            self.assertTrue(game.seed(s))
        self.assertFalse(game.seed("dd"))
        self.assertFalse(game.seed("dcd"))
        for word in ("da", "db", "dc", "dcd", "dcb", "dcaaaa"):
            rule = checks.scripted(word+"d"*36)
            self.replay(rule, 8)

    def test_restoring_room_really_needs_a_new_window(self):
        k = 6
        for index, (s, w) in enumerate(checks.families(k)):
            for end in ("Bdd", "AdD", "AdA", "Aaa", "Acd"):
                source = s+w[:-1]+end
                full = restore(game.letters(source[:-2]))
                self.assertTrue(all(minimum(y)[0] >= 2*k for y in full.worlds))
                out = self.replay(checks.scripted(source), k)
                self.assertEqual(out["branch"], "overflow-"+("1" if not index else "2"))
                self.assertEqual(out["skipped"], 2)
                self.assertIsNone(out["clip"])

    def test_controls_and_independent_continuation(self):
        for k in (4, 7, 10):
            self.assertEqual(checks.rescues(k), independent.recovery(k))
            for row in checks.controls(k):
                row["needs"] = list(map(list, row["needs"]))
                independent.control(row)
                row["needs"][0][0] -= 1
                with self.assertRaises(ValueError):
                    independent.control(row)

    def test_reject_corrupt_physical_start(self):
        sample = next(checks.samples(6))
        self.assertEqual(independent.trace(sample), 23)
        sample["record"]["bit"] ^= 1
        with self.assertRaises(ValueError):
            independent.trace(sample)

    def test_input_checks(self):
        for k in (True, 1, 0, 1.5):
            with self.assertRaises(ValueError):
                game.challenge([0]*4, k)
        for start, bit in ((-1, 0), (2, 0), (0, 2), (False, 1)):
            with self.assertRaises(ValueError):
                game.challenge([0]*4, 7, start, bit)
        for rule in ([], [0], [0, 0, 1, 4]):
            with self.assertRaises(ValueError):
                game.challenge(rule, 8)


if __name__ == "__main__":
    unittest.main()
