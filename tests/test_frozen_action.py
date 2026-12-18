"""End-to-end behavior of the frozen controllers and their lower certificates."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import unittest

from local_self_modeling.frozen_action import (
    best, compatible, critical, curve, deploy, freeze, gap, responses, solve, stab,
)
from local_self_modeling.frozen_action_audit import strict_example, terminal_failure
from local_self_modeling.response_continuum import (
    bracket, codebook, compress, continuum_parameters, gain_interval, grid_optima,
)
from local_self_modeling.validation import read_validation
from scripts import audit_frozen_action as independent


def traces(law, h, p, q):
    """Actual external disturbances, no use of the codebook during calibration."""
    a, b = law
    for signs in product((-1, 0, 1), repeat=2*h):
        x = F(0)
        reports = []
        for t in range(h):
            x = a*x+b+signs[t]*p
            reports.append(x+signs[h+t]*q)
        yield reports


class ActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "results/frozen-action.json.gz"
        cls.archive = read_validation(path)["result"]

    def test_exact_step_and_strict_endpoints(self):
        laws = [(0, 1), (0, 2)]
        self.assertEqual(solve(laws, 1, F(1, 3), F(1, 6), 1, 2)[0], F(1, 3))
        self.assertEqual(solve(laws, 1, F(1, 3), F(1, 7), 1, 2)[0], 0)
        self.assertEqual(solve(laws, 0, 0, 0, 1, 2)[0], F(1, 3))
        self.assertEqual(solve(laws, 1, 0, 0, 1, 1)[0], F(1, 3))
        self.assertEqual(stab([(F(0), F(1, 2), (1, 1)), (F(1, 2), F(1), (2, 2))]),
                         ([F(1, 2)], [(1, 1)]))

    def test_saturation_duplicates_and_response_length(self):
        laws = [(F(1, 2), F(1, 2))]*2
        self.assertEqual(solve(laws, 1, 0, 0, 1, 8), (F(1, 2), [F(1)]))
        self.assertEqual(solve(laws, 4, 1, 1, 3, 1), (F(1, 8), [F(1)]))
        self.assertEqual(solve([(0, 1), (1, 1)], 1, 0, 0, 2, 2)[0], F(1, 3))
        self.assertEqual(solve([(0, 1), (1, 1)], 2, 0, 0, 2, 2)[0], 0)

    def test_actual_trajectories_and_late_controller(self):
        laws = [(0, F(2, 3)), (F(1, 3), F(1)), (F(1, 2), F(3, 2)), (1, 2)]
        p, q = F(1, 4), F(1, 8)
        for m, length in product((1, 2, 4), (1, 3)):
            cost, code = solve(laws, 2, p, q, length, m)
            self.assertLessEqual(len(code), m)
            for i, law in enumerate(laws):
                for history in traces(law, 2, p, q):
                    self.assertIn(i, compatible(laws, history, p, q))
                    index = freeze(laws, history, p, q, length, cost, code)
                    for g in (-1, F(1, 3), 1):
                        u = deploy(code, index, g)
                        self.assertLessEqual(abs(u), 1)
                        # Compare two executions from the same nonzero state and disturbances.
                        x = y = F(19, 7)
                        a, b = law
                        for k in range(length):
                            x = a*x + b*u + p*(-1)**k
                            y = a*y + p*(-1)**k
                        self.assertLessEqual(abs((x-y)-g), cost)

    def test_counterexamples(self):
        self.assertEqual(strict_example(), self.archive["illustration"])
        self.assertEqual(terminal_failure(), self.archive["tracking"])
        self.assertEqual(self.archive["illustration"]["optimal"], "5/13")
        self.assertEqual([row[1] for row in terminal_failure()], ["1/3", "1", "1/2", "1/10", "1/100"])

    def test_sharp_family_of_all_memory_sizes(self):
        for m in range(2, 8):
            r = 1+F(1, 4*m)
            laws = [(0, r**i) for i in range(2*m)]
            p = (r-1)*r**(2*m-2)/2
            self.assertLess(2*p, r*r-1)
            self.assertEqual(solve(laws, 1, p, 0, 1, m)[0], gap(1, r*r))
            self.assertEqual(solve(laws, 1, p, 0, 1, 2*m)[0], gap(1, r))
            self.assertEqual(solve(laws, 1, 0, 0, 1, m)[0], gap(1, r))

    def test_three_laws_never_exceed_separate_costs(self):
        # Exhaust every pair relation, even ones that have no scalar realization.
        for beta in combinations(map(F, ("1/2", "1", "3/2", "2", "3")), 3):
            singles = [(i, i) for i in range(3)]
            perfect = best(curve(beta, singles), 2)[0]
            for mask in range(8):
                pairs = singles + [p for i, p in enumerate(combinations(range(3), 2)) if mask >> i & 1]
                rows = curve(beta, pairs)
                self.assertEqual(best(rows, 2)[0], max(perfect, best(rows, 3)[0]))

    def test_independent_elimination(self):
        laws = ((F(1, 3), F(1, 4)), (F(2, 3), F(3, 4)))
        self.assertEqual(independent.critical(laws, 2, F(1), F(1, 64)), F(6, 19))
        for h in (0, 1, 2, 4):
            calculated = critical(laws, h, 1, F(1, 64))[0, 1]
            self.assertEqual(independent.critical(laws, h, F(1), F(1, 64)), calculated)
        first = self.archive["finite"]["panels"][0]["radii"][0]
        damaged = deepcopy(first["curves"][0])
        damaged["optimal"][0] = "0"
        with self.assertRaisesRegex(ValueError, "optimal costs"):
            independent.certify_curve([F(3, 2)**i for i in range(4)],
                                      list(map(tuple, first["pairs"])), damaged)

    def test_continuum_filter_and_code(self):
        a, p, q = F(1, 2), F(1, 8), F(1, 4)
        low, high, span = continuum_parameters(a, 1, 3, p, q, 3, 2)
        self.assertEqual((low, high), (F(3, 2), F(9, 2)))
        lo, hi = bracket(low, high, span, 3, 64)
        self.assertLessEqual(hi-lo, F(1, 2**64))
        with self.assertRaises(ValueError):
            codebook(low, high, span, 3, lo)
        constants = codebook(low, high, span, 3, hi)
        for b in [F(1), F(2), F(3)]:
            for tape in traces((a, b), 3, p, q):
                lower, upper = gain_interval(a, 1, 3, p, q, tape)
                self.assertLessEqual(lower, b)
                self.assertLessEqual(b, upper)
                self.assertLessEqual((upper-lower)*F(3, 2), span)
                self.assertEqual(compatible([(a, lower), (a, upper)], tape, p, q), [0, 1])
                index = compress(a, 1, 3, p, q, tape, 2, hi, constants)
                self.assertLessEqual(abs(deploy(constants, index, 1)*b*F(3, 2)-1), hi)

    def test_continuum_edge_cases(self):
        self.assertEqual(bracket(1, 4, 3, 100, 32), (F(3, 5), F(3, 5)))
        self.assertEqual(codebook(1, 4, 3, 1, F(3, 5)), [F(2, 5)])
        with self.assertRaises(ValueError):
            codebook(1, 4, 1, 1000, F(1, 3))
        lo, hi = bracket(1, 4, 0, 2, 64)
        self.assertLessEqual(lo, F(1, 3))
        self.assertGreaterEqual(hi, F(1, 3))
        self.assertEqual(grid_optima(F(1), F(4), F(3), 8, [1, 4]), [F(3, 5)]*2)

    def test_invalid_observations_inputs_and_unordered_plants(self):
        with self.assertRaises(ValueError):
            gain_interval(1, 1, 2, 0, 0, [1, 3])
        with self.assertRaises(ValueError):
            compatible([(0, 1)], [2], 0, 0)
        for laws in ([], [(0, 0)], [(1, 1), (0, 2)], [(1, 2), (1, 1)]):
            with self.assertRaises(ValueError):
                responses(laws, 1)
        for h, p, s, length, m in ((-1, 0, 0, 1, 1), (1, -1, 1, 1, 1),
                                    (1, 0, 0, 0, 1), (1, 0, 0, 1, 0)):
            with self.assertRaises(ValueError):
                solve([(0, 1)], h, p, s, length, m)
