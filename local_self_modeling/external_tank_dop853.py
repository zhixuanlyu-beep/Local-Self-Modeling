"""Replay the four-tank DOP853 calibration independent of host BLAS dispatch.

The frozen calibration used OpenBLAS 0.3.30's SkylakeX reduction order.
Changing the grouping by even one ulp perturbs finite differences. Spell
out just the two small contractions, without requiring AVX-512, patching
NumPy/SciPy globals, or relaxing the exact archive comparison.
"""

import numpy as np
import scipy
from scipy.integrate import DOP853

from .external_float import binary64_fma


def _stage_dot(x, y, fma):
    total = 0.0
    for i in range(0, len(x), 4):
        remaining = len(x) - i
        if remaining == 1:
            return total + x[i] * y[i]
        # Four-term blocks, then a two-term block and/or a scalar tail.
        block = fma(x[i], y[i], x[i + 1] * y[i + 1])
        if remaining >= 4:
            block = fma(x[i + 2], y[i + 2], block)
            block = fma(x[i + 3], y[i + 3], block)
        total += block
        if remaining == 3:
            total += x[i + 2] * y[i + 2]
    return total


def _dense_dot(x, y, fma):
    lanes = [fma(x[i + 8], y[i + 8], x[i] * y[i]) for i in range(8)]
    a, b, c, d, e, f, g, h = lanes
    return ((a + b) + (c + d)) + ((e + f) + (g + h))


class _Weights(np.ndarray):
    """Intercept np.dot only for this solver instance's tableau coefficients."""

    def __array_function__(self, func, types, args, kwargs):
        if func is not np.dot:
            return super().__array_function__(func, types, args, kwargs)
        if (len(args) == 2 and not kwargs
                and all(isinstance(x, np.ndarray) and x.dtype == np.float64 for x in args)):
            left, right = args
            if right.ndim == 1 and 1 <= right.size <= 15 and left.shape == (4, right.size):
                vector = right.tolist()
                return np.array([_stage_dot(row, vector, binary64_fma()) for row in left.tolist()])
            if left.shape == (4, 16) and right.shape == (16, 4):
                cols = right.T.tolist()
                return np.array([[_dense_dot(row, col, binary64_fma()) for col in cols] for row in left.tolist()])
        raise RuntimeError("unsupported four-tank DOP853 contraction")


class TankDOP853(DOP853):
    """Specialize only the pinned real four-state SciPy calibration method."""

    def __init__(self, *args, **kwargs):
        if scipy.__version__ != "1.17.0":
            raise RuntimeError("four-tank calibration requires SciPy 1.17.0")
        super().__init__(*args, **kwargs)
        if self.n != 4 or self.y.dtype != np.float64:
            raise RuntimeError("four-tank calibration requires four real states")
        if self.n_stages != 12:
            raise RuntimeError("unsupported DOP853 stage count")
        shapes = {"A": (12, 12), "B": (12,), "E3": (13,), "E5": (13,),
                  "A_EXTRA": (3, 16), "D": (4, 16)}
        for name, shape in shapes.items():
            weights = getattr(self, name, None)
            if not isinstance(weights, np.ndarray) or weights.shape != shape or weights.dtype != np.float64:
                raise RuntimeError(f"unsupported DOP853 tableau: {name}")
            setattr(self, name, weights.view(_Weights))
