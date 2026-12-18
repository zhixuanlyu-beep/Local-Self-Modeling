from fractions import Fraction as F
from itertools import product
from pathlib import Path
from random import Random
from unittest import TestCase

from local_self_modeling.cross_mechanism_holdout import compatible, path_edge, threshold
from local_self_modeling.mixed_probe_horizon import BASE, boundary, illustrative
from local_self_modeling.paired_viability import backward, cut, forward, halfplanes, shared_history
from local_self_modeling.validation import read_validation


class MixedHorizon(TestCase):
    def test_first_counterexample_and_endpoints(self):
        edge, t, last = boundary(BASE, 2, 1, F(1, 64))
        self.assertEqual((edge, t, last), (F(6, 19), 1, F(88, 291)))
        self.assertFalse(compatible((1, 1), last, last/64))
        self.assertTrue(compatible((1, 1), edge, edge/64))
        demo = illustrative()
        self.assertEqual(demo["same"][0], demo["flip"][0])
        self.assertEqual(demo["crossing_compatible"], [True, False])

    def test_old_special_cases_and_limits(self):
        for h in range(1, 30):
            self.assertEqual(boundary(BASE, h, 1, 0)[0], path_edge(h))
            self.assertEqual(boundary(BASE, h, 0, 1)[0], threshold(h, 0, 1))
            for a, b, c, d in ((0, 0, 1, 1), (1, 1, 1, 2), (F(1, 2), 0, 2, 1)):
                t = sum(c**i for i in range(h-1))
                old = F(d-b+(c-a)*d*t, 2+(c-a)*t)
                self.assertEqual(boundary(((a, b), (c, d)), h, 1, 0)[0], old)
        for p, s in ((1, 1), (1, F(1, 64)), (0, 1), (1, 0)):
            limit = F(15, 8)/(F(9, 2)*p+2*s)
            values = [boundary(BASE, h, p, s)[0] for h in (1, 2, 3, 10, 80)]
            self.assertEqual(values, sorted(values))
            self.assertGreaterEqual(limit, values[-1])
            self.assertLess(limit-values[-1], F(1, 10**12))

    def test_independent_scalar_recursion(self):
        # Minimal positive-path gap. The old negative gap can be clipped to
        # -2s by reducing the low-law disturbance, then used as next-step slack.
        rng = Random(72547)
        for _ in range(150):
            a, c = sorted(F(rng.randrange(10), 7) for _ in range(2))
            b, d = sorted(F(rng.randrange(1, 9), 5) for _ in range(2))
            h = rng.randrange(1, 14)
            q = F(rng.randrange(30), 91)
            edge, _, _ = boundary(((a, b), (c, d)), h, 1, q)
            for p in {edge, max(0, edge-F(1, 10000))}:
                s = p*q
                y = gap = F(0)
                for _ in range(h):
                    gap = max(-2*s, a*gap+(c-a)*y+d-b-2*p)
                    y = c*y+d-p
                    if gap > 2*s:
                        break
                self.assertEqual(gap <= 2*s, p >= edge)

    def test_interior_adaptive_probes(self):
        def policy(history):
            if not history:
                return F(1)
            return -history[-1]/(1+abs(history[-1]))
        for laws in (BASE, ((0, 1), (1, 1)), ((1, 1), (2, 3)), ((1, 1), (1, 1))):
            for h in (1, 3, 7):
                e, _, _ = boundary(laws, h, 1, F(1, 8))
                layers = backward(laws, h, e, e/8)
                rows = shared_history(laws, layers, e, e/8, policy)
                self.assertEqual(len(rows), h)
                self.assertTrue(all(abs(x-y) <= e/4 for _, x, y, _ in rows))

    def test_degeneracies(self):
        for x, y in product((0, 1), repeat=2):
            laws = ((0, x), (0, y))
            self.assertEqual(bool(backward(laws, 2, 0, 0)), x == y)
            self.assertEqual(bool(forward(laws, [1, -1], 0, 0)), x == y)
        for original in [[(0, 0)], [(0, 0), (1, 1)], [(1, 0), (1, 1)]]:
            poly = [(-2, -2), (2, -2), (2, 2), (-2, 2)]
            for u, v, l in halfplanes(original):
                poly = cut(poly, u, v, l)
            self.assertEqual(poly, original)
        with self.assertRaises(ValueError):
            boundary(((0, 2), (1, 1)), 2, 1, 0)
        with self.assertRaises(ValueError):
            boundary(BASE, 2, 0, 0)

    def test_all_report_cells(self):
        path = Path(__file__).resolve().parents[1] / "results/mixed-probe-horizon.json.gz"
        evidence = read_validation(path)
        data = evidence["result"]
        self.assertEqual(data["disagreements"], 0)
        self.assertEqual(data["endpoint_underestimates"], 769)
        self.assertEqual(data["radius_tests"], 13860)
        self.assertEqual(len(data["rows"]), 135)
        scales = [tuple(map(F, x)) for x in evidence["protocol"]["scales"]]
        for params, block in zip(data["ordered_laws"], data["rows"], strict=True):
            (a, b), (c, d) = [tuple(map(F, x)) for x in params]
            self.assertEqual(len(block), 36)
            for i, (edge, cut_at, last, checks) in enumerate(block):
                h = 1+i % 6
                p, q = scales[i//6]
                expected = [[0, 0]] if F(edge) else []
                self.assertEqual(checks, expected+[[1, 1], [1, 1]])
                # At the endpoint-only threshold an older negative separation
                # beyond the sensor band creates an additional active constraint.
                y = x = F(0)
                clipped = False
                for _ in range(h-1):
                    y = c*y+d-p*F(last)
                    x = a*x+b+p*F(last)
                    clipped |= (y-x < -2*q*F(last))
                self.assertEqual(bool(cut_at), a > 0 and clipped)
        self.assertTrue(all(c[-1] == [2, 0, 0] for c in data["exhaustive_words"]))
