"""Exact reduction checks in the pinned external-feedback environment."""

from hashlib import sha256
from importlib.util import find_spec
import unittest
from unittest.mock import patch

HAS_SCIPY = find_spec("scipy") is not None
if HAS_SCIPY:
    import numpy as np
    import scipy
    from scipy.integrate import DOP853, solve_ivp

    from local_self_modeling.external_tank_dop853 import TankDOP853, _Weights


@unittest.skipUnless(HAS_SCIPY and scipy.__version__ == "1.17.0", "pinned SciPy 1.17.0 not installed")
class TankDOP853Tests(unittest.TestCase):
    def test_fused_multiply_add_and_tail(self):
        # The exact product is 1 - eps**2, but binary64 multiplication alone gives 1.
        eps = 2.0**-52
        vector = np.array([1 - eps, -1.0, 0.0]).view(_Weights)
        rows = np.tile([1 + eps, 1.0, 0.0], (4, 1))
        self.assertEqual(np.dot(rows, vector).tolist(), [-eps**2] * 4)
        vector[2] = rows[:, 2] = 1.0
        self.assertEqual(np.dot(rows, vector).tolist(), [1.0] * 4)

        weights = np.zeros((4, 16)).view(_Weights)
        stages = np.zeros((16, 4))
        weights[:, 0], stages[0, :] = -1.0, 1.0
        weights[:, 8], stages[8, :] = 1 + eps, 1 - eps
        self.assertEqual(np.dot(weights, stages).tolist(), [[-eps**2] * 4] * 4)

    def test_pinned_dense_output(self):
        # Reference: unmodified SciPy 1.17.0, OpenBLAS 0.3.30 SkylakeX.
        # Two prescribed steps and five samples exercise both contractions.
        before = DOP853.A
        run = solve_ivp(lambda t, y: (y + t) * (1.0 - y), (0.0, 1.0), [.125, .25, .5, .75],
                        method=TankDOP853, first_step=.5, max_step=.5, rtol=.01, atol=1e-4,
                        t_eval=[.125, .375, .625, .875, 1.0])
        self.assertTrue(run.success)
        self.assertIs(DOP853.A, before)
        self.assertEqual(sha256(run.y.astype("<f8").tobytes()).hexdigest(),
                         "8e632f2652b593d09f5e845473c3cda37a1f37212b1392694eb3255fadb920f0")

    def test_refuse_unsupported_method_and_shapes(self):
        def solve(n=4):
            return TankDOP853(lambda t, y: -y, 0, np.ones(n), 1)
        with patch.object(scipy, "__version__", "0.0"):
            with self.assertRaisesRegex(RuntimeError, "SciPy"):
                solve()
        with self.assertRaisesRegex(RuntimeError, "four real states"):
            solve(3)
        with patch.object(TankDOP853, "D", np.zeros((4, 15))):
            with self.assertRaisesRegex(RuntimeError, "tableau"):
                solve()
        with self.assertRaisesRegex(RuntimeError, "contraction"):
            np.dot(np.zeros((4, 16)).view(_Weights), np.zeros((16, 3)))
