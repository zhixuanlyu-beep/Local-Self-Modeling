"""Binary64 arithmetic shared by the small pinned external-study reductions."""

from functools import cache


@cache
def binary64_fma():
    try:
        from math import fma
    except ImportError:  # Pinned CPython 3.12 on Linux, before math.fma.
        from ctypes import CDLL, c_double

        try:
            fma = CDLL(None).fma
        except AttributeError as exc:
            raise RuntimeError("external replay requires binary64 libm fma") from exc
        fma.argtypes = [c_double] * 3
        fma.restype = c_double
    return fma


def fused_dot(left, right):
    """Sequential fused dot product, as in the archived four-outcome KL sum."""
    fma = binary64_fma()
    total = 0.0
    for x, y in zip(left, right, strict=True):
        total = fma(x, y, total)
    return total
